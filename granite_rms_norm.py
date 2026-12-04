"""Fused single-row RMS normalization for Granite BF16 inference."""

import torch
import triton
import triton.language as tl
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeDecoderLayer, GraniteMoeRMSNorm

from granite_router import project_and_select, select_experts


@triton.jit
def _rms_norm(x, w, out, residual, combined, D: tl.constexpr, BLOCK: tl.constexpr,
              EPS: tl.constexpr, ADD_RESIDUAL: tl.constexpr = False, SCALE: tl.constexpr = 1.0,
              EXPERTS: tl.constexpr = 0, EXPERT_TILE: tl.constexpr = 1):
    lane = tl.arange(0, BLOCK)
    if EXPERTS:
        expert = tl.arange(0, EXPERT_TILE)
        rows = tl.load(x + expert[:, None] * D + lane[None, :],
                       (expert[:, None] < EXPERTS) & (lane[None, :] < D), 0)
        val = tl.sum(rows.to(tl.float32), 0).to(tl.bfloat16).to(tl.float32)
    else:
        val = tl.load(x + lane, lane < D, 0).to(tl.float32)
    if ADD_RESIDUAL:
        val = (val * SCALE).to(tl.bfloat16).to(tl.float32)
        skip = tl.load(residual + lane, lane < D, 0).to(tl.float32)
        cast = (skip + val).to(tl.bfloat16)
        tl.store(combined + lane, cast, lane < D)
        val = cast.to(tl.float32)
    weight = tl.load(w + lane, lane < D, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(val * val, 0) * (1.0 / D) + EPS)
    rounded = (val * inv).to(tl.bfloat16).to(tl.float32)
    tl.store(out + lane, weight * rounded, lane < D)


class DecodeRMSNorm(GraniteMoeRMSNorm):
    """Use a single launch for a contiguous single BF16 row during inference."""

    def __init__(self, original):
        torch.nn.Module.__init__(self)
        self.weight = original.weight
        self.variance_epsilon = original.variance_epsilon
        self.train(original.training)

    def _supports(self, hidden_states):
        width = self.weight.numel()
        return not (
            torch.is_grad_enabled() or not hidden_states.is_cuda or not hidden_states.is_contiguous()
            or hidden_states.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16
            or self.weight.device != hidden_states.device or not self.weight.is_contiguous()
            or hidden_states.ndim == 0 or hidden_states.shape[-1] != width
            or hidden_states.numel() != width or not 1 <= width <= 8192
        )

    def forward(self, hidden_states):
        if not self._supports(hidden_states):
            return super().forward(hidden_states)
        width = self.weight.numel()
        out = torch.empty_like(hidden_states)
        with torch.cuda.device(hidden_states.device):
            _rms_norm[(1,)](hidden_states, self.weight, out, None, None, width, triton.next_power_of_2(width),
                            self.variance_epsilon, num_warps=4, enable_fp_fusion=False)
        return out


    def add_scaled(self, residual, update, scale):
        if (not self._supports(update) or residual.shape != update.shape
                or residual.dtype != update.dtype or residual.device != update.device
                or not residual.is_contiguous()):
            combined = residual + update * scale
            return combined, self(combined)
        width = self.weight.numel()
        combined, normalized = torch.empty_like(residual), torch.empty_like(residual)
        with torch.cuda.device(update.device):
            _rms_norm[(1,)](
                update, self.weight, normalized, residual, combined, width, triton.next_power_of_2(width),
                self.variance_epsilon, True, scale, num_warps=4, enable_fp_fusion=False,
            )
        return combined, normalized


    def add_scaled_experts(self, residual, rows, scale):
        width = self.weight.numel()
        if (not self._supports(residual) or rows.ndim != 2 or rows.shape[1] != width
                or rows.dtype != residual.dtype or rows.device != residual.device
                or not rows.is_contiguous() or not 1 <= rows.shape[0] <= 16 or width > 2048):
            return self.add_scaled(residual, rows.sum(dim=0, keepdim=True).reshape(residual.shape), scale)
        combined, normalized = torch.empty_like(residual), torch.empty_like(residual)
        count = rows.shape[0]
        with torch.cuda.device(residual.device):
            _rms_norm[(1,)](
                rows, self.weight, normalized, residual, combined, width, triton.next_power_of_2(width),
                self.variance_epsilon, True, scale, count, triton.next_power_of_2(count),
                num_warps=4, enable_fp_fusion=False,
            )
        return combined, normalized


class ResidualNormDecoder(GraniteMoeDecoderLayer):
    """Preserve Granite's layer interface while fusing the attention residual and norm."""

    def __init__(self, original):
        torch.nn.Module.__init__(self)
        self.hidden_size = original.hidden_size
        self.self_attn = original.self_attn
        self.input_layernorm = original.input_layernorm
        self.post_attention_layernorm = original.post_attention_layernorm
        self.block_sparse_moe = original.block_sparse_moe
        self.residual_multiplier = original.residual_multiplier
        self.train(original.training)

    def forward(self, hidden_states, attention_mask=None, past_key_values=None,
                position_embeddings=None, **kwargs):
        # Layer ordering follows Apache-2.0 Transformers GraniteMoeDecoderLayer (v5.20.0).
        if hidden_states.numel() != self.hidden_size or torch.is_grad_enabled():
            return super().forward(hidden_states, attention_mask=attention_mask,
                                   past_key_values=past_key_values, position_embeddings=position_embeddings,
                                   **kwargs)
        residual, moe = self.residual_components(
            hidden_states, self.input_layernorm(hidden_states), attention_mask=attention_mask,
            past_key_values=past_key_values, position_embeddings=position_embeddings, **kwargs,
        )
        return residual + moe * self.residual_multiplier

    def residual_components(self, hidden_states, normalized, *, expert_rows=False, fused_router=False, router_projection=False,
                            **attention_kwargs):
        update, _ = self.self_attn(hidden_states=normalized, **attention_kwargs)
        residual, normalized = self.post_attention_layernorm.add_scaled(
            hidden_states, update, self.residual_multiplier
        )
        if expert_rows:
            moe = self.block_sparse_moe
            flat = normalized.reshape(1, -1)
            if router_projection:
                ids, probabilities = project_and_select(flat, moe.router.weight, moe.router.top_k)
            elif fused_router:
                logits = torch.nn.functional.linear(flat, moe.router.weight)
                ids, probabilities = select_experts(logits, moe.router.top_k)
            else:
                ids, probabilities, _ = moe.router(flat)
            rows = moe.experts.weighted_rows(flat, ids, probabilities)
            if rows is None:
                raise ValueError("Expert row fusion requires the direct BF16 decoder")
            return residual, rows
        return residual, self.block_sparse_moe(normalized)



def install_decode_rms_norm(model, *, fuse_residual=False):
    """Replace the two per-layer norms and the final norm of a Granite model."""
    for index, layer in enumerate(model.model.layers):
        layer.input_layernorm = DecodeRMSNorm(layer.input_layernorm)
        layer.post_attention_layernorm = DecodeRMSNorm(layer.post_attention_layernorm)
        if fuse_residual:
            model.model.layers[index] = ResidualNormDecoder(layer)
    model.model.norm = DecodeRMSNorm(model.model.norm)
