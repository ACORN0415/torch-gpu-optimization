"""Inference-only FP32 linear with a fixed reduction and no weight upcast buffer."""

from functools import partial

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias


@triton.jit
def _ieee_partials(a, weight, partials, m, n, k, a_pitch, w_pitch,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPAN: tl.constexpr,
                   FLAT_GRID: tl.constexpr = False):
    if FLAT_GRID:
        program = tl.program_id(0).to(tl.int64)
        m_tiles = tl.cdiv(tl.cast(m, tl.int64), BM)
        n_tiles = tl.cdiv(tl.cast(n, tl.int64), BN)
        row_tile = program % m_tiles
        col_tile = program // m_tiles % n_tiles
        split = program // (m_tiles * n_tiles)
    else:
        row_tile = tl.program_id(0).to(tl.int64)
        col_tile = tl.program_id(1).to(tl.int64)
        split = tl.program_id(2).to(tl.int64)
    row = row_tile * BM + tl.arange(0, BM)
    col = col_tile * BN + tl.arange(0, BN)
    lane = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    start = split * SPAN
    for block in range(tl.minimum(tl.cdiv(k - start, BK), SPAN // BK)):
        depth = start + block * BK + lane
        x = tl.load(a + row[:, None] * a_pitch + depth[None, :],
                    (row[:, None] < m) & (depth[None, :] < k), 0)
        w = tl.load(weight + col[None, :] * w_pitch + depth[:, None],
                    (col[None, :] < n) & (depth[:, None] < k), 0).to(tl.float32)
        acc = tl.dot(x, w, acc, input_precision="ieee")
    index = (split * m + row[:, None]) * n + col[None, :]
    tl.store(partials + index, acc, (row[:, None] < m) & (col[None, :] < n))


@triton.jit
def _sum_partials_in_order(partials, out, count, splits, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(partials + index, index < count, 0)
    for split in range(1, splits):
        value += tl.load(partials + split.to(tl.int64) * count + index, index < count, 0)
    tl.store(out + index, value, index < count)


def prepare_linear_ieee(a, weight, *, split_k=512, out=None):
    """Bind a CUDA FP32 activation and FP16/BF16/FP32 rows of weights.

    The result is FP32. K is split into contiguous buckets of split_k entries,
    and partials are added in ascending order. The callable keeps its output
    and scratch alive. Update input contents in place and serialize calls
    using the same binding. Warm it before capturing a CUDA Graph.
    """
    weight_dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if (a.ndim != 2 or weight.ndim != 2 or a.shape[1] != weight.shape[1] or not a.is_cuda
            or a.dtype != torch.float32 or weight.dtype not in weight_dtypes or weight.device != a.device
            or any(item.is_neg() or not (item.is_contiguous() or (
                item.stride(1) == 1 and item.stride(0) >= item.shape[1]
            )) for item in (a, weight))):
        raise ValueError("Expected compatible CUDA FP32 activations and contiguous rows of floating-point weights")
    if type(split_k) is not int or split_k not in (128, 256, 512, 1024, 2048):
        raise ValueError("Expected split_k in {128, 256, 512, 1024, 2048}")

    m, k = a.shape
    n = weight.shape[0]
    if out is None:
        out = a.new_empty((m, n))
    elif (out.shape != (m, n) or out.dtype != torch.float32 or out.device != a.device
          or out.is_neg() or not out.is_contiguous() or _storage_alias(out, a) or _storage_alias(out, weight)):
        raise ValueError("Expected a contiguous, non-aliasing CUDA FP32 output")
    if not m or not n:
        return lambda: out
    if not k:
        return out.zero_

    splits = triton.cdiv(k, split_k)
    bm, bn, bk, sum_block = 16, 32, 16, 128
    rows, columns = triton.cdiv(m, bm), triton.cdiv(n, bn)
    flat = max(columns, splits) > 65_535
    grid = (rows * columns * splits,) if flat else (rows, columns, splits)
    sum_grid = (triton.cdiv(m * n, sum_block),)
    if grid[0] >= 2**31 or (splits > 1 and sum_grid[0] >= 2**31):
        raise ValueError("Matrix exceeds the CUDA grid limit")
    with torch.cuda.device(a.device):
        partials = a.new_empty((splits, m, n)) if splits > 1 else out
    dot = partial(_ieee_partials[grid],
                  a, weight, partials, m, n, k, a.stride(0), weight.stride(0), bm, bn, bk, split_k,
                  FLAT_GRID=flat, num_warps=4, num_stages=1)
    reduce = partial(_sum_partials_in_order[sum_grid],
                     partials, out, m * n, splits, sum_block, num_warps=4) if splits > 1 else None

    def launch():
        with torch.cuda.device(a.device):
            dot()
            if reduce is not None:
                reduce()
        return out

    return launch


def linear_ieee(a, weight, *, split_k=512, out=None):
    """Compute a @ weight.T with a fixed split order and FP32 output."""
    return prepare_linear_ieee(a, weight, split_k=split_k, out=out)()
