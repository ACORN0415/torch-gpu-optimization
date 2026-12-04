"""Experimental single-token W8A16 projections for the Granite benchmark."""

import torch
import triton
import triton.language as tl

from moe_forward import combine


@triton.jit
def _project(a, weights, scales, ids, out,
             expert_stride, weight_n_stride, weight_k_stride, scale_stride, a_stride,
             k: tl.constexpr, n: tl.constexpr, block_k: tl.constexpr, block_n: tl.constexpr,
             swiglu: tl.constexpr):
    assignment = tl.program_id(0)
    expert = tl.load(ids + assignment).to(tl.int64)
    columns = tl.program_id(1) * block_n + tl.arange(0, block_n)
    rows = tl.arange(0, block_k)
    x = tl.load(a + (0 if swiglu else assignment * a_stride) + rows, rows < k, 0).to(tl.float32)
    address = (weights + expert * expert_stride + columns[:, None] * weight_n_stride
               + rows[None, :] * weight_k_stride)
    mask = (columns[:, None] < n) & (rows[None, :] < k)
    codes = tl.load(address, mask, 0).to(tl.float32)
    scale = scales + expert * scale_stride + columns
    value = tl.sum(codes * x[None, :], 1) * tl.load(scale, columns < n, 0)
    if swiglu:
        up_codes = tl.load(address + n * weight_n_stride, mask, 0).to(tl.float32)
        up = tl.sum(up_codes * x[None, :], 1) * tl.load(scale + n, columns < n, 0)
        dtype = out.dtype.element_ty
        gate = value.to(dtype).to(tl.float32)
        active = (gate / (1 + tl.exp(-gate))).to(dtype).to(tl.float32)
        value = active * up.to(dtype).to(tl.float32)
    tl.store(out + assignment * n + columns, value, columns < n)


def project(a, weights, scales, expert_ids, *, swiglu, out=None):
    """Project contiguous activations using INT8 weights and contiguous output scales.

    The gate/up path shares one activation row for all assignments. The down
    path consumes one contiguous row per assignment. IDs must be contiguous
    and valid. An optional output buffer must be contiguous.
    """
    k, n = weights.shape[1:]
    if swiglu:
        n //= 2
    if out is None:
        out = a.new_empty((expert_ids.numel(), n))
    block_n = 8
    _project[(expert_ids.numel(), triton.cdiv(n, block_n))](
        a, weights, scales, expert_ids, out, weights.stride(0), weights.stride(2), weights.stride(1),
        scales.stride(0), a.stride(0), k, n, triton.next_power_of_2(k), block_n,
        swiglu, num_warps=4,
    )
    return out


def single_token(a, up, down, scales, expert_ids, probabilities):
    """Evaluate the two projections in top-k order and reuse ordered combination."""
    ids = expert_ids.contiguous()
    hidden = project(a.contiguous(), up, scales[0], ids, swiglu=True)
    projected = project(hidden, down, scales[1], ids, swiglu=False)
    return combine(projected, None, probabilities.contiguous())
