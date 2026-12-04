"""Fuse single-token BF16 expert selection and routing probabilities."""

import torch
import triton
import triton.language as tl


@triton.jit
def _route(logits, indices, weights, E: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    score = tl.load(logits + lane, lane < E, float("-inf"))
    bits = score.to(tl.uint16, bitcast=True).to(tl.uint32)
    bits = tl.where(score == 0, 0, bits)
    ordered = tl.where(bits & 0x8000 != 0, bits ^ 0xFFFF, bits ^ 0x8000)
    # Sort descending score and prefer lower expert IDs for equal scores.
    keys = tl.where(lane < E, (ordered << 8) | (255 - lane).to(tl.uint32), 0)
    sorted_keys = tl.sort(keys, descending=True)
    selected = (255 - (sorted_keys & 255)).to(tl.int32)
    active = lane < K
    picked = tl.load(logits + selected, active, float("-inf")).to(tl.float32)
    exponent = tl.extra.cuda.libdevice.exp(picked - tl.max(picked, 0))
    probability = tl.div_rn(exponent, tl.sum(exponent, 0))
    tl.store(indices + lane, selected, active)
    tl.store(weights + lane, probability, active)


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
