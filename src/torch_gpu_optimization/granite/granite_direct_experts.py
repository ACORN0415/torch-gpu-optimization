"""Index resident BF16 expert matrices directly for one-token Granite decode."""

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.grouped.reference.grouped_gemm import _gemm_tile


@triton.jit
def _indexed_projection(a, w, ids, out, probabilities, N: tl.constexpr, K: tl.constexpr,
                        E: tl.constexpr, SHARED: tl.constexpr, GATE: tl.constexpr):
    row = tl.program_id(0)
    expert = tl.load(ids + row)
    if expert >= 0 and expert < E:
        _gemm_tile(a, w, out, expert, row, row + 1, tl.program_id(1), N, K,
                   0 if SHARED else K, 1, (2 * N if GATE else N) * K, 1, K, N, 1,
                   16, 64, 32, SWIGLU=GATE, SWIGLU_IEEE=GATE, output_weights=probabilities)
    else:
        c = tl.program_id(1) * 64 + tl.arange(0, 64)
        tl.store(out + row.to(tl.int64) * N + c, 0, c < N)


def _project(a, weight, ids, shared, *, gate=False, probabilities=None):
    experts, n, k = weight.shape
    if gate:
        n //= 2
    out = a.new_empty((ids.numel(), n))
    _indexed_projection[(ids.numel(), triton.cdiv(n, 64))](
        a, weight, ids, out, probabilities, n, k, experts, shared, gate, num_warps=4, num_stages=3,
    )
    return out


class DirectExperts(torch.nn.Module):
    """Retain the original expert API and weights for the prefill fallback."""

    def __init__(self, original):
        super().__init__()
        self.original = original
        self.enabled = True
        self.fuse_gate = False
        self.fuse_down_weight = False
        self.train(original.training)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        weighted = self.weighted_rows(hidden_states, top_k_index, top_k_weights)
        if weighted is None:
            return self.original(hidden_states, top_k_index, top_k_weights)
        return weighted.sum(dim=0, keepdim=True).to(hidden_states.dtype)

    def weighted_rows(self, hidden_states, top_k_index, top_k_weights):
        e = self.original
        if (not self.enabled or torch.is_grad_enabled() or hidden_states.shape[0] != 1 or not hidden_states.is_cuda
                or hidden_states.dtype != torch.bfloat16 or e.is_transposed or not e.has_gate
                or not e.is_concatenated or e.has_bias or e.has_post_expert_norm or e._is_expert_parallel
                or top_k_index.dtype not in (torch.int32, torch.int64)
                or top_k_index.device != hidden_states.device or top_k_weights.device != hidden_states.device
                or top_k_weights.dtype != hidden_states.dtype or top_k_weights.shape != top_k_index.shape
                or not 1 <= top_k_index.numel() <= 16):
            return None
        up, down = e.gate_up_proj, e.down_proj
        if any(t.device != hidden_states.device or t.dtype != hidden_states.dtype
               or not t.is_contiguous() for t in (up, down)):
            return None
        ids = top_k_index.reshape(-1).contiguous()
        fuse_gate = self.fuse_gate and e.config.hidden_act == "silu"
        probability = top_k_weights.reshape(-1)
        with torch.cuda.device(hidden_states.device):
            first = _project(hidden_states.contiguous(), up, ids, True, gate=fuse_gate)
            activated = first if fuse_gate else e._apply_gate(first).contiguous()
            projected = _project(activated, down, ids, False,
                                 probabilities=probability.contiguous() if self.fuse_down_weight else None)
        return projected if self.fuse_down_weight else projected * probability[:, None]


def install_direct_experts(model):
    """Select indexed BF16 weight loads only for one-row expert calls."""
    for layer in model.model.layers:
        moe = layer.block_sparse_moe
        moe.experts = DirectExperts(moe.experts)
