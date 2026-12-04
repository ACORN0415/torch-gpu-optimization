"""Fused single-row RMS normalization for Granite BF16 inference."""

import torch
import triton
import triton.language as tl
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeRMSNorm


@triton.jit
def _rms_norm(x, w, out, D: tl.constexpr, BLOCK: tl.constexpr, EPS: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    val = tl.load(x + lane, lane < D, 0).to(tl.float32)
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

    def forward(self, hidden_states):
        width = self.weight.numel()
        if (
            torch.is_grad_enabled() or not hidden_states.is_cuda or not hidden_states.is_contiguous()
            or hidden_states.dtype != torch.bfloat16 or self.weight.dtype != torch.bfloat16
            or self.weight.device != hidden_states.device or not self.weight.is_contiguous()
            or hidden_states.ndim == 0 or hidden_states.shape[-1] != width
            or hidden_states.numel() != width or not 1 <= width <= 8192
        ):
            return super().forward(hidden_states)
        out = torch.empty_like(hidden_states)
        with torch.cuda.device(hidden_states.device):
            _rms_norm[(1,)](hidden_states, self.weight, out, width, triton.next_power_of_2(width),
                            self.variance_epsilon, num_warps=4, enable_fp_fusion=False)
        return out


def install_decode_rms_norm(model):
    """Replace the two per-layer norms and the final norm of a Granite model."""
    for layer in model.model.layers:
        layer.input_layernorm = DecodeRMSNorm(layer.input_layernorm)
        layer.post_attention_layernorm = DecodeRMSNorm(layer.post_attention_layernorm)
    model.model.norm = DecodeRMSNorm(model.model.norm)
