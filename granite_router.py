"""Fuse single-token BF16 expert selection and routing probabilities."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sort_and_normalize(score, lane, indices, weights, E: tl.constexpr, K: tl.constexpr):
    bits = score.to(tl.uint16, bitcast=True).to(tl.uint32)
    bits = tl.where(score == 0, 0, bits)
    ordered = tl.where(bits & 0x8000 != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    # Sort descending score and prefer lower expert IDs for equal scores.
    keys = tl.where(lane < E, (ordered << 8) | (255 - lane).to(tl.uint32), 0)
    sorted_keys = tl.sort(keys, descending=True)
    selected = (255 - (sorted_keys & 255)).to(tl.int32)
    active = lane < K
    rank = sorted_keys >> 8
    selected_bits = tl.where(rank & 0x8000 != 0, rank ^ 0x8000, rank ^ 0xFFFF)
    picked = selected_bits.to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    picked = tl.where(active, picked, float("-inf"))
    exponent = tl.extra.cuda.libdevice.exp(picked - tl.max(picked, 0))
    probability = tl.div_rn(exponent, tl.sum(exponent, 0))
    tl.store(indices + lane, selected, active)
    tl.store(weights + lane, probability, active)


@triton.jit
def _route(logits, indices, weights, E: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    score = tl.load(logits + lane, lane < E, float("-inf"))
    _sort_and_normalize(score, lane, indices, weights, E, K)


@triton.jit
def _project_route(activation, router, indices, weights, E: tl.constexpr, D: tl.constexpr,
                   K: tl.constexpr, EB: tl.constexpr, DB: tl.constexpr):
    expert = tl.arange(0, EB)
    feature = tl.arange(0, DB)
    a = tl.load(activation + feature, feature < D, 0).to(tl.float32)
    w = tl.load(router + expert[:, None] * D + feature[None, :],
                (expert[:, None] < E) & (feature[None, :] < D), 0).to(tl.float32)
    score = tl.sum(w * a[None, :], 1).to(tl.bfloat16)
    _sort_and_normalize(score, expert, indices, weights, E, K)


def select_experts(logits, top_k):
    """Select experts from finite BF16 logits, using lower IDs to break ties."""
    if (logits.ndim != 2 or logits.shape[0] != 1 or not logits.is_cuda
            or logits.dtype != torch.bfloat16 or not logits.is_contiguous()
            or not 1 <= top_k <= logits.shape[1] <= 256):
        raise ValueError("Expected one contiguous CUDA BF16 row of at most 256 expert scores")
    experts = logits.shape[1]
    ids = torch.empty((1, top_k), dtype=torch.int64, device=logits.device)
    weights = torch.empty((1, top_k), dtype=torch.bfloat16, device=logits.device)
    with torch.cuda.device(logits.device):
        _route[(1,)](logits, ids, weights, experts, top_k, triton.next_power_of_2(experts), num_warps=4)
    return ids, weights

def project_and_select(activation, router, top_k):
    """Apply the bias-free BF16 router and selection in a single launch."""
    if (activation.ndim != 2 or activation.shape[0] != 1 or router.ndim != 2
            or activation.shape[1] != router.shape[1] or not 1 <= top_k <= router.shape[0] <= 256):
        raise ValueError("Expected a single activation row and matching expert router")
    e, d = router.shape
    if (not activation.is_cuda or router.device != activation.device
            or activation.dtype != torch.bfloat16 or router.dtype != torch.bfloat16):
        raise ValueError("Expected BF16 activation and router weights on the same CUDA device")
    if (e > 64 or not 1 <= d <= 2048 or not activation.is_contiguous() or not router.is_contiguous()):
        return select_experts(torch.nn.functional.linear(activation, router), top_k)
    ids = torch.empty((1, top_k), dtype=torch.int64, device=activation.device)
    weights = torch.empty((1, top_k), dtype=torch.bfloat16, device=activation.device)
    with torch.cuda.device(activation.device):
        _project_route[(1,)](activation, router, ids, weights, e, d, top_k, triton.next_power_of_2(e),
                             triton.next_power_of_2(d), num_warps=8, enable_fp_fusion=False)
    return ids, weights
