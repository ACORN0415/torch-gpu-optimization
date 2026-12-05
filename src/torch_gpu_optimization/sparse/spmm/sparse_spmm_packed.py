"""CSR SpMM with short rows packed into one program and long rows streamed."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias
from torch_gpu_optimization.sparse.spmm.sparse_spmm import (
    _CSR_COLUMN_DTYPES, _compute_spmm_tile, _spmm_epilogue, _store_spmm_zeros, _sum_csr_spmm_range,
)


class PackedSpMMRows(NamedTuple):
    row_ids: torch.Tensor
    short_count: int
    long_count: int
    max_short: int
    nnz: int

    def to(self, device):
        return self._replace(row_ids=self.row_ids.to(device))


def make_packed_spmm_rows(offsets, *, max_short=8):
    """Group fixed CPU CSR rows into short, long and empty lists, in row order."""
    if (offsets.device.type != "cpu" or offsets.dtype != torch.int32
            or offsets.ndim != 1 or not offsets.numel()):
        raise ValueError("Expected one-dimensional CPU int32 CSR offsets")
    if type(max_short) is not int or max_short not in (2, 4, 8, 16):
        raise ValueError("Expected a short row degree limit of 2, 4, 8 or 16")
    if offsets[0].item() != 0 or (offsets[1:] < offsets[:-1]).any():
        raise ValueError("Expected nondecreasing offsets starting at zero")
    degrees = offsets.diff()
    short = torch.where((degrees > 0) & (degrees <= max_short))[0].int()
    long = torch.where(degrees > max_short)[0].int()
    empty = torch.where(degrees == 0)[0].int()
    return PackedSpMMRows(torch.cat((short, long, empty)), short.numel(), long.numel(), max_short,
                          offsets[-1].item())


@triton.jit
def _packed_short_rows(tile, row_ptr, cols, values, dense, out, rows, short_count, width,
                       N: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    col_tiles = tl.cdiv(N, BN)
    _packed_short_channel(tile // col_tiles, tile % col_tiles, row_ptr, cols, values,
                          dense, out, rows, short_count, width, N, BM, BK, BN, N)


@triton.jit
def _packed_short_channel(tile, channel_tile, row_ptr, cols, values, dense, out,
                          rows, short_count, width, N: tl.constexpr, BM: tl.constexpr,
                          BK: tl.constexpr, BN: tl.constexpr, OUT_STRIDE: tl.constexpr,
                          bias=None, RELU: tl.constexpr = False):
    ids = tile.to(tl.int64) * BM + tl.arange(0, BM)
    live = ids < short_count
    row = tl.load(rows + ids, live, 0).to(tl.int64)
    start = tl.load(row_ptr + row, live, 0).to(tl.int64)
    stop = tl.load(row_ptr + row + 1, live, 0).to(tl.int64)
    entry = start[:, None] + tl.arange(0, BK)[None, :]
    valid = live[:, None] & (entry < stop[:, None])
    col = tl.load(cols + entry, valid, 0).to(tl.int64)
    value = tl.load(values + entry, valid, 0).to(tl.float32)
    channel = channel_tile * BN + tl.arange(0, BN)
    feature = tl.load(dense + col[:, :, None] * width + channel[None, None, :],
                      valid[:, :, None] & (channel[None, None, :] < N), 0).to(tl.float32)
    result = tl.sum(value[:, :, None] * feature, axis=1)
    if bias is not None or RELU:
        shift = tl.load(bias + channel, channel < N, 0)[None, :] if bias is not None else None
        result = _spmm_epilogue(result, shift, RELU)
    tl.store(out + row[:, None] * OUT_STRIDE + channel[None, :], result,
             live[:, None] & (channel[None, :] < N))


@triton.jit
def _packed_csr_spmm(row_ptr, cols, values, dense, out, rows, short_count, long_count,
                     empty_count, packed_tiles, regular_tiles, width, N: tl.constexpr,
                     BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    tile = tl.program_id(0)
    if tile < packed_tiles:
        _packed_short_rows(tile, row_ptr, cols, values, dense, out, rows, short_count, width, N, BM, BK, BN)
    elif tile < regular_tiles:
        _compute_spmm_tile(tile - packed_tiles, row_ptr, cols, values, dense, out, None,
                           rows + short_count, width, N, BN, 8, 0, True)
    else:
        _store_spmm_zeros(tile - regular_tiles, out, rows + short_count + long_count, empty_count,
                          N, 16, BN)


def packed_csr_spmm(offsets, columns, values, dense, plan, *, rows_per_cta=4, block_n=32,
                    num_warps=2, output_dtype=torch.float32, out=None):
    """Multiply with FP32 accumulation and a plan from the same CSR offsets.

    Columns may use int32, uint8 or uint16; IDs and plan contents are trusted.
    Refresh the plan if offsets change.
    Optional out is a contiguous non-aliasing output tensor.
    """
    if (offsets.ndim != 1 or not offsets.numel() or columns.ndim != 1
            or columns.shape != values.shape or dense.ndim != 2 or not dense.is_cuda
            or offsets.dtype != torch.int32 or columns.dtype not in _CSR_COLUMN_DTYPES
            or values.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or dense.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or dense.stride(1) != 1 or dense.stride(0) < dense.shape[1]
            or any(x.device != dense.device or not x.is_contiguous()
                   for x in (offsets, columns, values, plan.row_ids))):
        raise ValueError("Expected compatible CUDA CSR and dense tensors")
    rows, width = offsets.numel() - 1, dense.shape[1]
    if (plan.row_ids.shape != (rows,) or plan.row_ids.dtype != torch.int32
            or not 0 <= plan.short_count <= rows or not 0 <= plan.long_count <= rows - plan.short_count
            or plan.max_short not in (2, 4, 8, 16) or plan.nnz != columns.numel()):
        raise ValueError("Expected a packed row plan for the input CSR")
    if (type(rows_per_cta) is not int or rows_per_cta not in (2, 4, 8)
            or type(block_n) is not int or block_n not in (16, 32, 64)
            or type(num_warps) is not int or num_warps not in (1, 2, 4)):
        raise ValueError("Unsupported SpMM packed tile or warp count")
    if output_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Expected FP32, FP16 or BF16 SpMM output")
    if out is None:
        out = dense.new_empty((rows, width), dtype=output_dtype)
    elif (out.shape != (rows, width) or out.dtype != output_dtype or out.device != dense.device
          or not out.is_contiguous() or out.requires_grad
          or any(_storage_alias(out, x) for x in (offsets, columns, values, dense, plan.row_ids))):
        raise ValueError("Expected a contiguous non-aliasing SpMM output")
    if out.numel():
        empty = rows - plan.short_count - plan.long_count
        columns_per_row = triton.cdiv(width, block_n)
        packed_tiles = triton.cdiv(plan.short_count, rows_per_cta) * columns_per_row
        regular_tiles = packed_tiles + plan.long_count * columns_per_row
        total = regular_tiles + triton.cdiv(empty, 16) * columns_per_row
        with torch.cuda.device(dense.device):
            _packed_csr_spmm[(total,)](
                offsets, columns, values, dense, out, plan.row_ids, plan.short_count, plan.long_count,
                empty, packed_tiles, regular_tiles, dense.stride(0), width, rows_per_cta, plan.max_short,
                block_n, num_warps=num_warps,
            )
    return out


@triton.jit
def _natural_row_products(columns, values, dense, start, stop, channel, pitch,
                          N: tl.constexpr, BK: tl.constexpr):
    entry = start[:, None] + tl.arange(0, BK)[None, :]
    live = entry < stop[:, None]
    column = tl.load(columns + entry, live, 0).to(tl.int64)
    weight = tl.load(values + entry, live, 0).to(tl.float32)
    feature = tl.load(dense + column[:, :, None] * pitch + channel[None, None, :],
                      live[:, :, None] & (channel[None, None, :] < N), 0).to(tl.float32)
    return weight[:, :, None] * feature


@triton.jit
def _natural_csr_spmm(offsets, columns, values, dense, out, rows, pitch, N: tl.constexpr,
                      BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
                      PARALLEL_LONG: tl.constexpr, FLAT: tl.constexpr):
    if FLAT:
        tile = tl.program_id(0).to(tl.int64)
        columns_per_group: tl.constexpr = tl.cdiv(N, BN)
        row_tile = tile // columns_per_group
        column_tile = tile % columns_per_group
    else:
        row_tile = tl.program_id(0).to(tl.int64)
        column_tile = tl.program_id(1).to(tl.int64)
    first = row_tile * BM
    row = first + tl.arange(0, BM)
    start = tl.load(offsets + row, row < rows, 0).to(tl.int64)
    stop = tl.load(offsets + row + 1, row < rows, 0).to(tl.int64)
    channel = column_tile * BN + tl.arange(0, BN)
    max_degree = tl.max(stop - start, axis=0)
    address = out + row[:, None] * N + channel[None, :]
    live = (row[:, None] < rows) & (channel[None, :] < N)
    if max_degree == 0:
        tl.store(address, 0.0, live)
    elif max_degree <= BK:
        products = _natural_row_products(columns, values, dense, start, stop, channel, pitch, N, BK)
        tl.store(address, tl.sum(products, axis=1), live)
    elif PARALLEL_LONG:
        accum = tl.zeros((BM, BK, BN), tl.float32)
        for step in range(tl.cdiv(max_degree, BK)):
            accum += _natural_row_products(columns, values, dense, start + step * BK, stop, channel, pitch, N, BK)
        tl.store(address, tl.sum(accum, axis=1), live)
    else:
        for i in tl.static_range(BM):
            item = first + i
            lo = tl.load(offsets + item, item < rows, 0).to(tl.int64)
            hi = tl.load(offsets + item + 1, item < rows, 0).to(tl.int64)
            result = _sum_csr_spmm_range(columns, values, dense, lo, hi, channel, pitch, N, BK, BN)
            tl.store(out + item * N + channel, result, (item < rows) & (channel < N))


def _launch_natural_csr_spmm(offsets, columns, values, dense, out, block_n, num_warps):
    rows, width = out.shape
    row_tiles, channel_tiles = triton.cdiv(rows, 4), triton.cdiv(width, block_n)
    flat = channel_tiles > 65535
    grid = (row_tiles * channel_tiles,) if flat else (row_tiles, channel_tiles)
    if grid[0] >= 2**31:
        raise ValueError("Matrix exceeds the CUDA grid limit")
    with torch.cuda.device(dense.device):
        _natural_csr_spmm[grid](offsets, columns, values, dense, out, rows, dense.stride(0), width,
                                4, 8, block_n, width <= 16, flat, num_warps=num_warps)
    return out


def natural_csr_spmm(offsets, columns, values, dense, *, output_dtype=torch.float32, out=None):
    """Multiply CSR by dense features in FP32 without building row metadata.

    Each CTA owns a group of neighboring rows and loads their current degrees
    from the CSR offsets. A CUDA Graph may replay with new, valid CSR contents
    in the same buffers. Indices are trusted as in csr_spmm. The function
    supports pitched dense rows and an optional contiguous, non-aliasing out.
    """
    inputs = offsets, columns, values, dense
    floating = (torch.float32, torch.float16, torch.bfloat16)
    if (offsets.ndim != 1 or not offsets.numel() or offsets.dtype != torch.int32
            or columns.ndim != 1 or columns.dtype not in _CSR_COLUMN_DTYPES or values.shape != columns.shape
            or values.dtype not in floating or dense.ndim != 2 or dense.dtype not in floating
            or not dense.is_cuda or dense.stride(1) != 1 or dense.stride(0) < dense.shape[1]
            or any(x.device != dense.device or not x.is_contiguous() for x in inputs[:3])
            or any(x.is_neg() or x.requires_grad for x in inputs)):
        raise ValueError("Expected compatible CUDA CSR and dense inference tensors")
    if output_dtype not in floating:
        raise ValueError("Expected FP32, FP16 or BF16 SpMM output")
    rows, width = offsets.numel() - 1, dense.shape[1]
    if out is None:
        out = dense.new_empty((rows, width), dtype=output_dtype)
    elif (out.shape != (rows, width) or out.dtype != output_dtype or out.device != dense.device
          or not out.is_contiguous() or out.is_neg() or out.requires_grad
          or any(_storage_alias(out, x) for x in inputs)):
        raise ValueError("Expected a contiguous non-aliasing SpMM output")
    if not out.numel():
        return out
    block_n, num_warps = (16 if width <= 16 else 32), 2
    if width <= 8 and values.dtype == dense.dtype and dense.dtype in (torch.float16, torch.bfloat16):
        capability = torch.cuda.get_device_capability(dense.device)
        if capability == (8, 6) or (capability == (8, 9) and width <= 4):
            block_n, num_warps = triton.next_power_of_2(width), 1 if width == 8 else 2
    return _launch_natural_csr_spmm(offsets, columns, values, dense, out, block_n, num_warps)
