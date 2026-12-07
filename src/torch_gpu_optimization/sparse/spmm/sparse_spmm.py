"""Triton CSR SpMM experiments with optional row segmentation."""

from operator import index

import numpy as np
import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import _has_pitched_rows


_CSR_COLUMN_DTYPES = (torch.int32, torch.uint8, torch.uint16)


@triton.jit
def _spmm_epilogue(result, offset, RELU: tl.constexpr):
    adjusted = result + offset if offset is not None else result
    if RELU:
        adjusted = tl.where(adjusted < 0.0, 0.0, adjusted)
    return adjusted


@triton.jit
def _store_spmm_zeros(tile, out, empty_rows, count, N: tl.constexpr,
                    row_tile: tl.constexpr, col_tile: tl.constexpr, out_stride: tl.constexpr = None, bias=None, RELU: tl.constexpr = False):
    col_tiles = tl.cdiv(N, col_tile)
    i = (tile // col_tiles).to(tl.int64) * row_tile + tl.arange(0, row_tile)
    n = (tile % col_tiles) * col_tile + tl.arange(0, col_tile)
    row = tl.load(empty_rows + i, i < count, 0).to(tl.int64)
    fill = 0.0
    if bias is not None:
        fill = _spmm_epilogue(0.0, tl.load(bias + n, n < N, 0), RELU)[None, :]
    tl.store(out + row[:, None] * (N if out_stride is None else out_stride) + n[None, :], fill,
             (i[:, None] < count) & (n[None, :] < N))


@triton.jit
def _zero_spmm_rows(out, empty_rows, count, N: tl.constexpr,
                    row_tile: tl.constexpr, col_tile: tl.constexpr):
    _store_spmm_zeros(tl.program_id(0), out, empty_rows, count, N, row_tile, col_tile)


@triton.jit
def _fill_empty_run_tile(tile, bounds, out, BLOCK: tl.constexpr, BOUNDARY_ALIGNMENT: tl.constexpr):
    tile = tile.to(tl.int64)
    start = tl.multiple_of(tl.load(bounds + tile * 2).to(tl.int64), BOUNDARY_ALIGNMENT)
    stop = tl.multiple_of(tl.load(bounds + tile * 2 + 1).to(tl.int64), BOUNDARY_ALIGNMENT)
    base = tl.multiple_of(start // BLOCK * BLOCK, BLOCK)
    offsets = base + tl.arange(0, BLOCK)
    if BOUNDARY_ALIGNMENT * out.dtype.element_ty.primitive_bitwidth >= 128:
        tl.store(out + offsets, 0.0, (offsets >= start) & (offsets < stop))
    else:
        if start == base and stop == base + BLOCK:
            tl.store(out + offsets, 0.0)
        else:
            tl.store(out + offsets, 0.0, (offsets >= start) & (offsets < stop))


@triton.jit
def _sum_csr_spmm_range(cols, values, dense, start, stop, channels, width, N: tl.constexpr,
                        block_k: tl.constexpr, block_n: tl.constexpr):
    offset = tl.arange(0, block_k)
    accumulator = tl.zeros((block_k, block_n), tl.float32)
    for i in range(start, stop, block_k):
        entry = i + offset
        column = tl.load(cols + entry, entry < stop, 0).to(tl.int64)
        value = tl.load(values + entry, entry < stop, 0).to(tl.float32)
        x = tl.load(dense + column[:, None] * width + channels[None, :],
                    (entry[:, None] < stop) & (channels[None, :] < N), 0).to(tl.float32)
        accumulator += value[:, None] * x
    return tl.sum(accumulator, axis=0)


@triton.jit
def _compute_spmm_tile(tile, row_ptr, cols, values, dense, out, segments, row_order, width, N: tl.constexpr,
              block_n: tl.constexpr, block_k: tl.constexpr, segment_size: tl.constexpr, ordered: tl.constexpr, out_stride: tl.constexpr = None, bias=None, RELU: tl.constexpr = False,
              LONG_K: tl.constexpr = 0, LONG_MIN_DEGREE: tl.constexpr = 0):
    tiles = tl.cdiv(N, block_n)
    pid = tile // tiles
    channel_tile = tile % tiles
    if segment_size:
        row = tl.load(segments + pid * 2)
        index = tl.load(segments + pid * 2 + 1).to(tl.int64)
        split = index >= 0
        start = tl.where(split, index, tl.load(row_ptr + row).to(tl.int64))
        row_end = tl.load(row_ptr + row + 1).to(tl.int64)
        stop = tl.where(split, tl.minimum(row_end, start + segment_size), row_end)
    else:
        row = tl.load(row_order + pid) if ordered else pid
        start = tl.load(row_ptr + row).to(tl.int64)
        stop = tl.load(row_ptr + row + 1).to(tl.int64)
    channels = channel_tile * block_n + tl.arange(0, block_n)
    if LONG_K:
        tl.static_assert(segment_size == 0)
        if stop - start >= LONG_MIN_DEGREE:
            result = _sum_csr_spmm_range(cols, values, dense, start, stop, channels, width, N, LONG_K, block_n)
        else:
            result = _sum_csr_spmm_range(cols, values, dense, start, stop, channels, width, N, block_k, block_n)
    else:
        result = _sum_csr_spmm_range(cols, values, dense, start, stop, channels, width, N, block_k, block_n)
    if bias is not None or RELU:
        tl.static_assert(segment_size == 0)
        shift = tl.load(bias + channels, channels < N, 0) if bias is not None else None
        result = _spmm_epilogue(result, shift, RELU)
    address = out + row.to(tl.int64) * (N if out_stride is None else out_stride) + channels
    if segment_size:
        if split:
            tl.atomic_add(address, result, channels < N, sem="relaxed")
        else:
            tl.store(address, result, channels < N)
    else:
        tl.store(address, result, channels < N)


@triton.jit
def _csr_spmm(row_ptr, cols, values, dense, out, segments, row_order, width, N: tl.constexpr,
              block_n: tl.constexpr, block_k: tl.constexpr, segment_size: tl.constexpr,
              ordered: tl.constexpr, empty_rows, empty_count, active_tiles, fused: tl.constexpr):
    tile = tl.program_id(0)
    if fused:
        if tile < active_tiles:
            _compute_spmm_tile(tile, row_ptr, cols, values, dense, out, segments, row_order,
                               width, N, block_n, block_k, segment_size, ordered)
        else:
            _store_spmm_zeros(tile - active_tiles, out, empty_rows, empty_count, N, 16, 128)
    else:
        _compute_spmm_tile(tile, row_ptr, cols, values, dense, out, segments, row_order,
                           width, N, block_n, block_k, segment_size, ordered)


def make_segment_plan(offsets, size, *, long_rows_only=False):
    """Build static (row, first-entry) metadata from CPU CSR offsets."""
    size = index(size)
    if (size < 1 or offsets.device.type != "cpu" or offsets.ndim != 1
            or offsets.dtype != torch.int32 or not offsets.numel()):
        raise ValueError("Expected one-dimensional CPU int32 offsets and a positive segment size")
    bounds = offsets.resolve_neg().numpy().astype(np.int64)
    degrees = np.diff(bounds)
    if bounds[0] != 0 or np.any(degrees < 0):
        raise ValueError("Expected nondecreasing CSR offsets starting at zero")
    # Clamping to the largest degree preserves the plan for arbitrarily large sizes.
    stride = min(size, max(1, int(degrees.max(initial=0))))
    counts = (degrees + stride - 1) // stride
    if long_rows_only:
        counts = np.maximum(counts, 1)
    starts = np.cumsum(counts) - counts
    rows = np.repeat(np.arange(degrees.size, dtype=np.int32), counts)
    entries = bounds[rows] + (np.arange(rows.size) - starts[rows]) * stride
    if long_rows_only:
        entries[degrees[rows] <= stride] = -1
    result = np.empty((rows.size, 2), dtype=np.int32)
    result[:, 0] = rows
    result[:, 1] = entries
    return torch.from_numpy(result)


def csr_spmm(offsets, columns, values, dense, *, segments=None, segment_size=0,
             block_k=8, num_warps=4, block_n=64, row_order=None, active_rows=None, empty_rows=None, fuse_empty=False,
             output_dtype=torch.float32, out=None):
    """Multiply FP32 GPU CSR by row-major FP32 or BF16 features.

    Feature rows may have a gap between them.

    Accumulate in FP32 and store in output_dtype. Segmented SpMM requires FP32 output.
    A supplied out must be contiguous, match the output shape and dtype,
    and share no storage with the inputs or row plans.

    Columns may use int32, uint8 or uint16 and must satisfy CSR invariants.
    Offsets are int32. A segment plan must be
    built for the same offsets and segment_size and refreshed if they change.
    An optional row_order is a CUDA int32 permutation of the output rows,
    used only for the unsegmented path. Each row must appear exactly once.
    Permutation contents are trusted, like CSR indices.
    Alternatively, active_rows lists every nonempty row exactly once.
    This static CUDA int32 plan must be refreshed when row occupancy changes.
    The output is zero-initialized before writing the selected rows.
    Optionally pass the complementary empty_rows CUDA int32 list to initialize
    only those rows. Lists must be disjoint and cover all output rows.
    fuse_empty schedules active and empty tiles in one launch.
    Split rows use nondeterministic FP32 atomics. Deterministic mode uses row tiles.
    """
    if (offsets.ndim != 1 or columns.ndim != 1 or columns.shape != values.shape or dense.ndim != 2
            or not dense.is_cuda or offsets.numel() == 0 or (segments is None) != (segment_size == 0)
            or offsets.dtype != torch.int32 or columns.dtype not in _CSR_COLUMN_DTYPES
            or values.dtype != torch.float32 or dense.dtype not in (torch.float32, torch.bfloat16)
            or not _has_pitched_rows(dense)
            or any(t.device != dense.device or not t.is_contiguous() for t in (offsets, columns, values))
            or (segments is not None and (segments.ndim != 2 or segments.shape[1] != 2
                                        or segments.dtype != torch.int32 or segments.device != dense.device
                                        or not segments.is_contiguous() or segment_size < 1))):
        raise ValueError("Incompatible CUDA CSR SpMM tensors or segment plan")
    if (type(block_k) is not int or block_k not in (8, 16, 32)
            or type(num_warps) is not int or num_warps not in (1, 2, 4)
            or type(block_n) is not int or block_n not in (64, 128)
            or (segment_size and (block_k, num_warps, block_n) != (8, 4, 64))):
        raise ValueError("Unsupported SpMM tile or warp count")
    if output_dtype not in (torch.float32, torch.bfloat16) or (segment_size and output_dtype != torch.float32):
        raise ValueError("SpMM expects FP32 or BF16 output, with FP32 required for segments")
    rows, width = offsets.numel() - 1, dense.shape[1]
    if row_order is not None and (
        segment_size or row_order.shape != (rows,) or row_order.dtype != torch.int32
        or row_order.device != dense.device or not row_order.is_contiguous()
    ):
        raise ValueError("Expected a contiguous CUDA int32 row permutation for unsegmented SpMM")
    if active_rows is not None and (
        segment_size or row_order is not None or active_rows.ndim != 1
        or active_rows.numel() > rows or active_rows.dtype != torch.int32
        or active_rows.device != dense.device or not active_rows.is_contiguous()
    ):
        raise ValueError("Expected contiguous CUDA int32 active rows for unsegmented SpMM")
    if empty_rows is not None and (
        active_rows is None or empty_rows.shape != (rows - active_rows.numel(),)
        or empty_rows.dtype != torch.int32 or empty_rows.device != dense.device
        or not empty_rows.is_contiguous()
    ):
        raise ValueError("Expected contiguous CUDA int32 empty rows that complement active rows")
    if fuse_empty and empty_rows is None:
        raise ValueError("Fused SpMM requires complementary empty rows")
    if out is not None and (
        not isinstance(out, torch.Tensor) or out.layout != torch.strided or out.shape != (rows, width)
        or out.device != dense.device or out.dtype != output_dtype or not out.is_contiguous()
        or out.is_neg() or out.requires_grad
        or any(t is not None and _storage_alias(out, t)
               for t in (offsets, columns, values, dense, segments, row_order, active_rows, empty_rows))
    ):
        raise ValueError("Expected a non-aliasing contiguous CSR SpMM output buffer")
    if segment_size and torch.are_deterministic_algorithms_enabled():
        segments, segment_size = None, 0
    if active_rows is not None:
        row_order = active_rows
    full_fill = segment_size or (active_rows is not None and empty_rows is None)
    if out is None:
        out = (dense.new_zeros((rows, width), dtype=output_dtype) if full_fill
               else dense.new_empty((rows, width), dtype=output_dtype))
    elif full_fill:
        out.zero_()
    programs = segments.shape[0] if segment_size else row_order.numel() if row_order is not None else rows
    empty_count = empty_rows.numel() if empty_rows is not None else 0
    active_tiles = programs * triton.cdiv(width, block_n)
    zero_tiles = triton.cdiv(empty_count, 16) * triton.cdiv(width, 128)
    fused = bool(fuse_empty and active_tiles and zero_tiles)
    if zero_tiles and not fused:
        with torch.cuda.device(dense.device):
            _zero_spmm_rows[(zero_tiles,)](
                out, empty_rows, empty_count, width, 16, 128, num_warps=4,
            )
    if active_tiles:
        with torch.cuda.device(dense.device):
            _csr_spmm[(active_tiles + (zero_tiles if fused else 0),)](
                offsets, columns, values, dense, out, segments, row_order, dense.stride(0), width, block_n, block_k,
                segment_size, row_order is not None, empty_rows if fused else None,
                empty_count if fused else 0, active_tiles if fused else 0, fused, num_warps=num_warps,
            )
    return out
