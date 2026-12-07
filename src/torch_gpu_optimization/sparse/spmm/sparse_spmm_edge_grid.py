"""Local row ordinals and deterministic reductions for fixed COO edge chunks."""

from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias
from torch_gpu_optimization.sparse.spmm.sparse_spmm import _CSR_COLUMN_DTYPES


class EdgeGridRows(NamedTuple):
    ordinals: torch.Tensor
    rows: torch.Tensor
    chunk_starts: torch.Tensor
    split_rows: torch.Tensor
    empty_rows: torch.Tensor
    row_count: int
    block: int

    def to(self, device):
        return EdgeGridRows(*(tensor.to(device) for tensor in self[:5]), self.row_count, self.block)


def make_edge_grid_spmm_rows(offsets, *, block=128):
    """Prepare compact row ordinals for fixed one-dimensional CPU CSR offsets."""
    if (offsets.device.type != "cpu" or offsets.dtype != torch.int32 or offsets.ndim != 1
            or not offsets.numel() or offsets.numel() - 1 > torch.iinfo(torch.int32).max):
        raise ValueError("Expected nonempty CPU int32 CSR offsets")
    if type(block) is not int or block not in (128, 256):
        raise ValueError("Expected an edge chunk of 128 or 256")
    bounds = offsets.resolve_neg().numpy()
    if bounds[0] != 0 or np.any(bounds[1:] < bounds[:-1]):
        raise ValueError("Expected nondecreasing CSR offsets starting at zero")
    degrees = np.diff(bounds)
    nnz = int(bounds[-1])
    chunk_edges = np.arange(0, nnz, block)
    edge_rows = np.repeat(np.arange(len(degrees), dtype=np.int32), degrees)
    heads = np.ones(nnz, dtype=np.bool_)
    heads[1:] = edge_rows[1:] != edge_rows[:-1]
    heads[chunk_edges] = True
    run_ids = np.cumsum(heads, dtype=np.int32) - 1
    chunk_starts = run_ids[chunk_edges]
    chunk_sizes = np.diff(chunk_edges, append=nnz)
    ordinals = run_ids - np.repeat(chunk_starts, chunk_sizes)
    cut_edges = chunk_edges[1:]
    cut_rows = edge_rows[cut_edges]
    split = np.unique(cut_rows[bounds[cut_rows] != cut_edges])
    empty = np.flatnonzero(degrees == 0).astype(np.int32)
    arrays = ordinals.astype(np.uint8), edge_rows[heads], chunk_starts, split, empty
    return EdgeGridRows(*(torch.from_numpy(array) for array in arrays), len(degrees), block)


@triton.jit
def _join_segments(left_row, left_sum, right_row, right_sum):
    return right_row, tl.where(left_row == right_row, left_sum + right_sum, right_sum)


@triton.jit
def _compact_chunk(ordinals, rows, chunk_starts, offsets, columns, values, dense, out,
                   tile, feature, lane, nnz, WIDTH: tl.constexpr, BLOCK: tl.constexpr, ORDERED: tl.constexpr):
    begin = tile.to(tl.int64) * BLOCK
    edge = begin + lane
    valid = edge < nnz
    run = tl.load(ordinals + edge, valid, 0).to(tl.int32)
    following = tl.load(ordinals + edge + 1, edge + 1 < nnz, 0).to(tl.int32)
    column = tl.load(columns + edge, valid, 0).to(tl.int64)
    sparse = tl.load(values + edge, valid, 0).to(tl.float32)
    feature_value = tl.load(dense + column * WIDTH + feature, valid, 0).to(tl.float32)
    _, partial = tl.associative_scan((run, sparse * feature_value), 0, _join_segments)
    last = valid & ((lane == BLOCK - 1) | (edge + 1 == nnz) | (following != run))
    row = tl.load(rows + tl.load(chunk_starts + tile) + run, last, 0).to(tl.int64)
    if ORDERED:
        start = tl.load(offsets + row, last, 0)
        stop = tl.load(offsets + row + 1, last, 0)
        complete = last & (start >= begin) & (stop <= begin + BLOCK)
        tl.store(out + row * WIDTH + feature, partial, complete)
    else:
        tl.atomic_add(out + row * WIDTH + feature, partial, last, sem="relaxed")


@triton.jit
def _complete_split_row(offsets, columns, values, dense, out, split_rows, index, feature, lane,
                        WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.load(split_rows + index).to(tl.int64)
    start = tl.load(offsets + row).to(tl.int64)
    stop = tl.load(offsets + row + 1).to(tl.int64)
    accumulator = tl.full((BLOCK,), 0.0, tl.float32)
    for entry in range(start, stop, BLOCK):
        edge = entry + lane
        valid = edge < stop
        column = tl.load(columns + edge, valid, 0).to(tl.int64)
        sparse = tl.load(values + edge, valid, 0).to(tl.float32)
        feature_value = tl.load(dense + column * WIDTH + feature, valid, 0).to(tl.float32)
        accumulator += sparse * feature_value
    tl.store(out + row * WIDTH + feature, tl.sum(accumulator, 0))


@triton.jit
def _compact_spmm(ordinals, rows, chunk_starts, split_rows, empty_rows, offsets, columns, values,
                  dense, out, nnz, edge_tiles, split_count, empty_count,
                  WIDTH: tl.constexpr, BLOCK: tl.constexpr, ORDERED: tl.constexpr):
    tile = tl.program_id(0)
    feature = tl.program_id(1)
    lane = tl.arange(0, BLOCK)
    if ORDERED:
        if tile < edge_tiles:
            _compact_chunk(ordinals, rows, chunk_starts, offsets, columns, values, dense, out,
                           tile, feature, lane, nnz, WIDTH, BLOCK, True)
        elif tile < edge_tiles + split_count:
            _complete_split_row(offsets, columns, values, dense, out, split_rows, tile - edge_tiles,
                                feature, lane, WIDTH, BLOCK)
        else:
            index = (tile - edge_tiles - split_count).to(tl.int64) * BLOCK + lane
            row = tl.load(empty_rows + index, index < empty_count, 0).to(tl.int64)
            tl.store(out + row * WIDTH + feature, 0.0, index < empty_count)
    else:
        _compact_chunk(ordinals, rows, chunk_starts, offsets, columns, values, dense, out,
                       tile, feature, lane, nnz, WIDTH, BLOCK, False)


def _launch_edge_grid_spmm(plan, offsets, columns, values, dense, out, *, ordered):
    edge_tiles = plan.chunk_starts.numel()
    split_count = plan.split_rows.numel()
    empty_count = plan.empty_rows.numel()
    width = dense.shape[1]
    block = plan.block
    tiles = edge_tiles
    if ordered:
        tiles += split_count + triton.cdiv(empty_count, block)
    else:
        out.zero_()
    if tiles and width:
        with torch.cuda.device(dense.device):
            _compact_spmm[(tiles, width)](*plan[:5], offsets, columns, values, dense, out, columns.numel(),
                                          edge_tiles, split_count, empty_count, width, block, ordered, num_warps=4)
    return out


def edge_grid_csr_spmm(offsets, columns, values, dense, plan, *, out=None):
    """Multiply a fixed CSR mask by one to four contiguous dense features.

    Use a plan built from the same offsets and moved to the input device.
    The offsets must stay fixed. Values, columns and dense features can change
    in their existing buffers between CUDA Graph replays. Each row is written
    exactly once with deterministic FP32 accumulation.
    """
    floating = (torch.float16, torch.bfloat16, torch.float32)
    inputs = offsets, columns, values, dense
    if (offsets.ndim != 1 or offsets.dtype != torch.int32 or not offsets.numel()
            or columns.ndim != 1 or columns.dtype not in _CSR_COLUMN_DTYPES
            or values.shape != columns.shape or values.dtype not in floating
            or dense.ndim != 2 or not 1 <= dense.shape[1] <= 4 or dense.dtype not in floating
            or not dense.is_cuda or any(t.device != dense.device or not t.is_contiguous()
                                       or t.is_neg() or t.requires_grad for t in inputs)):
        raise ValueError("Expected contiguous CUDA CSR tensors and one to four dense features")
    rows, width = offsets.numel() - 1, dense.shape[1]
    if (not isinstance(plan, EdgeGridRows) or plan.row_count != rows or plan.block not in (128, 256)
            or plan.ordinals.numel() != columns.numel()
            or plan.chunk_starts.numel() != triton.cdiv(columns.numel(), plan.block)
            or any(t.device != dense.device or t.ndim != 1 or not t.is_contiguous()
                   or t.is_neg() or t.dtype != dtype
                   for t, dtype in zip(plan[:5], (torch.uint8, *(torch.int32,) * 4), strict=True))):
        raise ValueError("Expected a matching CUDA edge-grid row plan")
    if out is None:
        out = dense.new_empty((rows, width), dtype=torch.float32)
    elif (not isinstance(out, torch.Tensor) or out.shape != (rows, width) or out.device != dense.device
          or out.dtype != torch.float32 or not out.is_contiguous() or out.is_neg() or out.requires_grad
          or any(_storage_alias(out, t) for t in (*inputs, *plan[:5]))):
        raise ValueError("Expected a contiguous non-aliasing FP32 output")
    return _launch_edge_grid_spmm(plan, offsets, columns, values, dense, out, ordered=True)
