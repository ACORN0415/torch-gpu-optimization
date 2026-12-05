"""Inference-only FP32 linear with a fixed reduction and no weight upcast buffer."""

from functools import partial

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias


@triton.jit
def _ieee_dot(a, weight, row, col, m, n, k, a_pitch, w_pitch, start,
              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPAN: tl.constexpr,
              PACKED_WEIGHT: tl.constexpr, FULL_COLUMNS: tl.constexpr, FULL_FEATURES: tl.constexpr):
    lane = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    steps = SPAN // BK if FULL_FEATURES else tl.minimum(tl.cdiv(k - start, BK), SPAN // BK)
    for block in range(steps):
        depth = start + block * BK + lane
        a_mask = row[:, None] < m
        w_mask = tl.full((BK, BN), True, tl.int1)
        if not FULL_FEATURES:
            a_mask = a_mask & (depth[None, :] < k)
            w_mask = w_mask & (depth[:, None] < k)
        if not FULL_COLUMNS:
            w_mask = w_mask & (col[None, :] < n)
        x = tl.load(a + row[:, None] * a_pitch + depth[None, :], a_mask, 0)
        if PACKED_WEIGHT:
            index = depth[:, None] * w_pitch + col[None, :]
        else:
            index = col[None, :] * w_pitch + depth[:, None]
        w = tl.load(weight + index, w_mask, 0).to(tl.float32)
        acc = tl.dot(x, w, acc, input_precision="ieee")
    return acc


@triton.jit
def _ieee_partials(a, weight, partials, m, n, k, a_pitch, w_pitch,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPAN: tl.constexpr,
                   FLAT_GRID: tl.constexpr = False, PACKED_WEIGHT: tl.constexpr = False,
                   INTERIOR_TILES: tl.constexpr = False):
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
    first_col = col_tile * BN
    col = first_col + tl.arange(0, BN)
    start = split * SPAN
    # A whole CTA can omit each mask when its tile remains inside the logical shape.
    if INTERIOR_TILES and first_col + BN <= n:
        if start + SPAN <= k:
            acc = _ieee_dot(a, weight, row, col, m, n, k, a_pitch, w_pitch, start,
                            BM, BN, BK, SPAN, PACKED_WEIGHT, True, True)
        else:
            acc = _ieee_dot(a, weight, row, col, m, n, k, a_pitch, w_pitch, start,
                            BM, BN, BK, SPAN, PACKED_WEIGHT, True, False)
    elif INTERIOR_TILES and start + SPAN <= k:
        acc = _ieee_dot(a, weight, row, col, m, n, k, a_pitch, w_pitch, start,
                        BM, BN, BK, SPAN, PACKED_WEIGHT, False, True)
    else:
        acc = _ieee_dot(a, weight, row, col, m, n, k, a_pitch, w_pitch, start,
                        BM, BN, BK, SPAN, PACKED_WEIGHT, False, False)
    index = (split * m + row[:, None]) * n + col[None, :]
    tl.store(partials + index, acc, (row[:, None] < m) & (col[None, :] < n))


@triton.jit
def _ieee_packed_partials(a, weight, partials, m, n, k, a_pitch, w_pitch,
                          SPAN: tl.constexpr, BLOCK: tl.constexpr, DOT_K: tl.constexpr,
                          FLAT_GRID: tl.constexpr):
    if FLAT_GRID:
        program = tl.program_id(0).to(tl.int64)
        tiles = tl.cdiv(tl.cast(n, tl.int64), BLOCK)
        col_tile = program % tiles
        row = program // tiles % m
        split = program // (tiles * m)
    else:
        col_tile = tl.program_id(0).to(tl.int64)
        row = tl.program_id(1).to(tl.int64)
        split = tl.program_id(2).to(tl.int64)
    col = col_tile * BLOCK + tl.arange(0, BLOCK)
    start = split * SPAN
    # The tiled IEEE dot executes zero FMAs up to the next reduction tile.
    # Keep the same padding so the two paths also agree on zero bits.
    stop = tl.minimum(start + SPAN, tl.cdiv(tl.cast(k, tl.int64), DOT_K) * DOT_K)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for depth in tl.range(start, stop, loop_unroll_factor=8):
        x = tl.load(a + row * a_pitch + depth, depth < k, 0)
        w = tl.load(weight + depth * w_pitch + col, (depth < k) & (col < n), 0).to(tl.float32)
        acc = tl.fma(x, w, acc)
    tl.store(partials + (split * m + row) * n + col, acc, col < n)


@triton.jit
def _sum_partials_in_order(partials, out, count, splits, BLOCK: tl.constexpr):
    index = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(partials + index, index < count, 0)
    for split in range(1, splits):
        value += tl.load(partials + split.to(tl.int64) * count + index, index < count, 0)
    tl.store(out + index, value, index < count)



_WEIGHT_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _unit_inner_stride(tensor):
    return tensor.stride(1) == 1 and tensor.stride(0) >= tensor.shape[1]


@torch.no_grad()
def pack_linear_ieee_weight(weight, *, align_columns=False):
    """Return logical (N, K) weights in K-by-N storage.

    Set align_columns to pad the physical row pitch to a multiple of 128
    elements. The logical shape is unchanged.

    May reuse a suitable view. When packing copies, later mutations of the
    original weights do not affect the returned tensor.
    """
    if weight.ndim != 2 or not weight.is_cuda or weight.dtype not in _WEIGHT_DTYPES or weight.is_neg():
        raise ValueError("Expected a CUDA FP16, BF16 or FP32 weight matrix")
    n, k = weight.shape
    if not align_columns or not (n and k) or n % 128 == 0:
        return weight.mT.contiguous().mT
    pitch = triton.cdiv(n, 128) * 128
    if weight.stride() == (1, pitch) and weight.data_ptr() % 16 == 0:
        return weight
    return weight.new_empty((k, pitch))[:, :n].mT.copy_(weight)


def prepare_linear_ieee(a, weight, *, split_k=512, out=None):
    """Bind a CUDA FP32 activation and FP16/BF16/FP32 rows of weights.

    The weights may use N-by-K or packed K-by-N storage. On SM86, sufficiently
    large packed workloads at batch one or two use one activation row per CTA.
    The result is FP32. K is split into contiguous buckets of split_k entries,
    and partials are added in ascending order. The callable keeps its output
    and scratch alive. Update input contents in place and serialize calls
    using the same binding. Warm it before capturing a CUDA Graph.
    """
    if (a.ndim != 2 or weight.ndim != 2 or a.shape[1] != weight.shape[1] or not a.is_cuda
            or a.dtype != torch.float32 or weight.dtype not in _WEIGHT_DTYPES or weight.device != a.device
            or a.is_neg() or weight.is_neg() or not (a.is_contiguous() or _unit_inner_stride(a))):
        raise ValueError("Expected compatible CUDA FP32 activations with contiguous rows and floating-point weights")
    packed = not (weight.is_contiguous() or _unit_inner_stride(weight))
    if packed and not _unit_inner_stride(weight.mT):
        raise ValueError("Expected N-by-K or K-by-N weight storage")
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
    packed_columns = triton.cdiv(n, 128)
    # The rowwise kernel needs enough CTAs per activation row to hide the
    # broadcast-load latency. Larger batches benefit from weight reuse.
    sm86_packed = (packed and weight.dtype != torch.float32
                   and torch.cuda.get_device_capability(a.device) == (8, 6))
    single_row = sm86_packed and m <= 2 and n >= 2048 and packed_columns * splits >= 128
    bm, bn, bk, warps, sum_block = 16, 32, 16, 4, 128
    if sm86_packed and not single_row and m <= 64 and min(n, k) >= 1024 and split_k == 512:
        wide = n >= 4096 or (m >= 32 and n >= 2048)
        bn, warps = (128, 4) if wide else (32, 2)
        # Keep the prior tail's zero FMAs. A final full 16-wide tile has
        # no padding FMA to normalize a negative zero before reduction.
        bk = 16 if k % 32 == 16 else 32
        if n >= 4096 and k >= 4096 and m > 16:
            bk, warps = 16, 2
    pitched_interior = (sm86_packed and 9 <= m <= 16 and n >= 4096 and k >= 2048 and split_k == 512
                        and n % 128 != 0 and weight.stride(1) % 128 == 0 and weight.data_ptr() % 16 == 0)
    if pitched_interior:
        bk, warps = 16, 2
    # A single short K span can write directly to the output. Two warps per
    # CTA allow more row/column tiles to run concurrently without extra scratch.
    if (sm86_packed and split_k == 512 and 17 <= m <= 64 and 3584 <= n <= 12288 and 256 <= k <= 512
            and a.stride(0) == k and weight.stride(1) == n):
        bn, warps = (64 if m > 32 and n >= 6144 else 32), 2
    if single_row:
        rows, columns = packed_columns, m
    else:
        rows, columns = triton.cdiv(m, bm), triton.cdiv(n, bn)
    flat = max(columns, splits) > 65_535
    grid = (rows * columns * splits,) if flat else (rows, columns, splits)
    sum_grid = (triton.cdiv(m * n, sum_block),)
    if grid[0] >= 2**31 or (splits > 1 and sum_grid[0] >= 2**31):
        raise ValueError("Matrix exceeds the CUDA grid limit")
    with torch.cuda.device(a.device):
        partials = a.new_empty((splits, m, n)) if splits > 1 else out
    pitch = weight.stride(1 if packed else 0)
    inputs = (a, weight, partials, m, n, k, a.stride(0), pitch)
    if single_row:
        dot = partial(_ieee_packed_partials[grid], *inputs, split_k, 128, bk, flat, num_warps=4)
    else:
        dot = partial(_ieee_partials[grid], *inputs, bm, bn, bk, split_k, FLAT_GRID=flat,
                      PACKED_WEIGHT=packed, INTERIOR_TILES=pitched_interior, num_warps=warps, num_stages=1)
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
