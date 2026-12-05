"""Fused top-k and selected-logit softmax for small CUDA MoE routers."""

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.moe.moe_forward import moe_forward


@triton.jit
def _expert_keys(values, expert, expert_block: tl.constexpr):
    # Order FP32 values as unsigned keys. For equal values, prefer smaller expert IDs.
    bits = tl.where(values == 0.0, 0.0, values).to(tl.uint32, bitcast=True)
    sign = (bits & 0x80000000) != 0
    order = bits ^ tl.where(sign, 0xFFFFFFFF, 0x80000000).to(tl.uint32)
    return (order.to(tl.uint64) << 32) | (expert_block - 1 - expert).to(tl.uint64)


@triton.jit
def _router(logits, ids, probabilities, experts: tl.constexpr, top_k: tl.constexpr,
            expert_block: tl.constexpr, selected_block: tl.constexpr, stride_row, stride_expert):
    token = tl.program_id(0)
    expert = tl.arange(0, expert_block)
    row = logits + token.to(tl.int64) * stride_row
    values = tl.load(row + expert * stride_expert, expert < experts, other=-float("inf")).to(tl.float32)
    keys = _expert_keys(values, expert, expert_block)
    if selected_block == 1:
        best = tl.full((1,), 0, tl.uint64) + tl.max(keys, 0)
    else:
        best = tl.topk(keys, selected_block)
    selected = expert_block - 1 - (best & 0xFFFFFFFF).to(tl.int32)
    position = tl.arange(0, selected_block)
    keep = position < top_k
    scores = tl.load(row + selected * stride_expert, keep, other=-float("inf")).to(tl.float32)
    weight = tl.exp(scores - tl.max(scores, 0))
    weight /= tl.sum(weight, 0)
    base = token.to(tl.int64) * top_k + position
    tl.store(ids + base, selected, keep)
    tl.store(probabilities + base, weight, keep)


@torch.no_grad()
def fused_topk_softmax(logits, top_k):
    """Return int32 experts and FP32 selected-logit probabilities.

    Supply finite CUDA logits. Equal scores are ordered by increasing expert ID.
    """
    if (logits.ndim != 2 or not logits.is_cuda
            or logits.dtype not in (torch.float16, torch.bfloat16, torch.float32)):
        raise ValueError("Expected a floating CUDA [tokens, experts] tensor")
    tokens, experts = logits.shape
    if not 1 <= top_k <= min(experts, 16) or experts > 1024:
        raise ValueError("Expected at most 1,024 experts and up to 16 selected experts")
    ids = torch.empty((tokens, top_k), device=logits.device, dtype=torch.int32)
    probabilities = torch.empty_like(ids, dtype=torch.float32)
    if tokens:
        with torch.cuda.device(logits.device):
            _router[(tokens,)](
                logits, ids, probabilities, experts, top_k,
                max(2, triton.next_power_of_2(experts)), triton.next_power_of_2(top_k),
                *logits.stride(), num_warps=4,
            )
    return ids, probabilities


@triton.jit
def _linear_router(
    a, projection, ids, probabilities, tokens, hidden, experts: tl.constexpr, top_k: tl.constexpr,
    stride_am, stride_ak, stride_wk, stride_we,
    block_m: tl.constexpr, block_k: tl.constexpr, expert_block: tl.constexpr,
    selected_block: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * block_m + tl.arange(0, block_m)
    expert = tl.arange(0, expert_block)
    inner = tl.arange(0, block_k)
    acc = tl.full((block_m, expert_block), 0, tl.float32)
    for tile in range(tl.cdiv(hidden, block_k)):
        depth = tile * block_k + inner
        left = tl.load(a + rows[:, None] * stride_am + depth[None, :] * stride_ak,
                       (rows[:, None] < tokens) & (depth[None, :] < hidden), 0)
        right = tl.load(projection + depth[:, None].to(tl.int64) * stride_wk + expert[None, :] * stride_we,
                        (depth[:, None] < hidden) & (expert[None, :] < experts), 0)
        acc = tl.dot(left, right, acc)

    # Match an eager projection returning the input floating-point dtype.
    rounded = acc.to(a.dtype.element_ty).to(tl.float32)
    scores = tl.where(expert[None, :] < experts, rounded, -float("inf"))
    keys = _expert_keys(scores, expert[None, :], expert_block)
    if selected_block == 1:
        best = tl.max(keys, 1)[:, None]
    else:
        best = tl.topk(keys, selected_block, dim=1)
    selected = expert_block - 1 - (best & 0xFFFFFFFF).to(tl.int32)
    pos = tl.arange(0, selected_block)
    keep = pos[None, :] < top_k
    picked = tl.gather(scores, selected, 1)
    picked = tl.where(keep, picked, -float("inf"))
    weight = tl.exp(picked - tl.max(picked, 1)[:, None])
    weight = weight / tl.sum(weight, 1)[:, None]
    base = rows[:, None] * top_k + pos[None, :]
    tl.store(ids + base, selected, (rows[:, None] < tokens) & keep)
    tl.store(probabilities + base, weight, (rows[:, None] < tokens) & keep)


@torch.no_grad()
def fused_linear_topk(a, projection, top_k):
    """Project [tokens, hidden] into a small expert set and return selected routing.

    The projection must produce finite logits. Equal scores favor lower expert IDs.
    """
    if (a.ndim != 2 or projection.ndim != 2 or not a.is_cuda or a.device != projection.device
            or a.dtype not in (torch.float16, torch.bfloat16) or a.dtype != projection.dtype
            or not a.shape[1] or a.shape[1] != projection.shape[0]):
        raise ValueError("Expected matching FP16 or BF16 CUDA projection matrices")
    tokens, hidden = a.shape
    experts = projection.shape[1]
    if not 1 <= top_k <= min(experts, 16) or experts > 128:
        raise ValueError("Expected at most 128 experts and up to 16 selected experts")
    ids = torch.empty((tokens, top_k), device=a.device, dtype=torch.int32)
    probabilities = torch.empty_like(ids, dtype=torch.float32)
    if tokens:
        with torch.cuda.device(a.device):
            _linear_router[(triton.cdiv(tokens, 16),)](
                a, projection, ids, probabilities, tokens, hidden, experts, top_k,
                *a.stride(), *projection.stride(), 16, 32,
                max(16, triton.next_power_of_2(experts)), triton.next_power_of_2(top_k),
                num_warps=4,
            )
    return ids, probabilities


def moe_forward_from_logits(a, gate_up, down, logits, top_k, **options):
    """Run the forward-only experts from precomputed router logits."""
    if gate_up.ndim != 3 or logits.ndim != 2 or logits.shape[1] != gate_up.shape[0]:
        raise ValueError("Router logits must contain one column per expert")
    ids, probabilities = fused_topk_softmax(logits, top_k)
    return moe_forward(a, gate_up, down, ids, probabilities, **options)


def moe_forward_from_projection(a, gate_up, down, projection, top_k, **options):
    """Run the experts with a fused linear router and top-k selection."""
    if gate_up.ndim != 3 or projection.ndim != 2 or projection.shape[1] != gate_up.shape[0]:
        raise ValueError("Router projection must produce one column per expert")
    ids, probabilities = fused_linear_topk(a, projection, top_k)
    return moe_forward(a, gate_up, down, ids, probabilities, **options)
