"""Local row ordinals and deterministic reductions for fixed COO edge chunks."""

from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import _has_pitched_rows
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


def _empty_grid(degrees, block, compress):
    is_empty = degrees == 0
    indices = np.flatnonzero(is_empty).astype(np.int32)
    words = block // 32
    if not compress or indices.size <= words + 1:
        return indices
    padded = np.pad(is_empty, (0, -is_empty.size % block)).reshape(-1, block)
    masks = np.packbits(padded, axis=1, bitorder="little").view(np.int32)
    occupied = np.flatnonzero(masks.any(axis=1)).astype(np.int32)
    if occupied.size * (words + 1) >= indices.size:
        return indices
    return np.column_stack((occupied, masks[occupied]))


def _edge_grid_ordinals(bounds, degrees, block, skip_split_edges):
    nnz = int(bounds[-1])
    chunk_edges = np.arange(0, nnz, block, dtype=np.int32)
    active_rows = np.flatnonzero(degrees).astype(np.int32)
    if active_rows.size == nnz:
        # Every edge is its own run, so the ordinals restart at each chunk.
        ordinals = np.tile(np.arange(block, dtype=np.uint8), chunk_edges.size)[:nnz]
        return ordinals, active_rows, chunk_edges, np.empty(0, dtype=np.int32)

    row_starts = bounds[active_rows]
    chunk_rows = np.searchsorted(row_starts, chunk_edges, side="right") - 1
    crosses = row_starts[chunk_rows] != chunk_edges
    crossing_edges = chunk_edges[crosses]
    crossing_rows = active_rows[chunk_rows[crosses]]

    # Every run starts at a nonempty row or at a chunk boundary inside a row.
    if crossing_edges.size:
        cut_positions = np.arange(crossing_edges.size) + np.searchsorted(row_starts, crossing_edges)
        run_starts = np.empty(active_rows.size + crossing_edges.size, dtype=np.int32)
        run_rows = np.empty_like(run_starts)
        row_heads = np.ones(run_starts.size, dtype=np.bool_)
        row_heads[cut_positions] = False
        run_starts[row_heads], run_rows[row_heads] = row_starts, active_rows
        run_starts[cut_positions], run_rows[cut_positions] = crossing_edges, crossing_rows
    else:
        run_starts, run_rows = row_starts, active_rows

    chunk_starts = np.searchsorted(run_starts, chunk_edges).astype(np.int32)
    runs_per_chunk = np.diff(chunk_starts, append=np.int32(run_rows.size))
    run_ordinals = np.arange(run_rows.size, dtype=np.int32) - np.repeat(chunk_starts, runs_per_chunk)
    ordinals = np.repeat(run_ordinals.astype(np.uint8), np.diff(run_starts, append=np.int32(nnz)))
    split = np.unique(crossing_rows)
    if skip_split_edges and split.size:
        # A cut inside a row excludes the last run on its left and the first on its right.
        upper = runs_per_chunk - np.append(crosses[1:], False)
        limits = 2 * upper + crosses
        chunk_starts = np.column_stack((chunk_starts, limits))
    return ordinals, run_rows, chunk_starts, split


def make_edge_grid_spmm_rows(offsets, *, block=128, compress_empty_rows=False, skip_split_edges=False):
    """Prepare row ordinals for fixed CPU CSR offsets.

    Request bitmaps for empty rows when reducing plan size matters. The plan
    uses a bitmap only when it stores fewer bytes than a list of row IDs.
    skip_split_edges records chunk boundaries to avoid loading split rows
    twice in the deterministic kernel.
    """
    if (offsets.device.type != "cpu" or offsets.dtype != torch.int32 or offsets.ndim != 1
            or not offsets.numel() or offsets.numel() - 1 > torch.iinfo(torch.int32).max):
        raise ValueError("Expected nonempty CPU int32 CSR offsets")
    if type(block) is not int or block not in (128, 256):
        raise ValueError("Expected an edge chunk of 128 or 256")
    if type(compress_empty_rows) is not bool:
        raise ValueError("compress_empty_rows must be a boolean")
    if type(skip_split_edges) is not bool:
        raise ValueError("skip_split_edges must be a boolean")
    bounds = offsets.resolve_neg().numpy()
    if bounds[0] != 0 or np.any(bounds[1:] < bounds[:-1]):
        raise ValueError("Expected nondecreasing CSR offsets starting at zero")
    degrees = np.diff(bounds)
    empty = _empty_grid(degrees, block, compress_empty_rows)
    arrays = (*_edge_grid_ordinals(bounds, degrees, block, skip_split_edges), empty)
    return EdgeGridRows(*(torch.from_numpy(array) for array in arrays), len(degrees), block)


@triton.jit
def _join_segments(left_row, left_sum, right_row, right_sum):
    return right_row, tl.where(left_row == right_row, left_sum + right_sum, right_sum)


@triton.jit
def _compact_chunk(ordinals, rows, chunk_starts, offsets, columns, values, dense, out,
                   tile, feature, lane, nnz, WIDTH: tl.constexpr, BLOCK: tl.constexpr, ORDERED: tl.constexpr,
                   HAS_LIMITS: tl.constexpr, FEATURE_TILE: tl.constexpr, DENSE_PITCH: tl.constexpr):
    begin = tile.to(tl.int64) * BLOCK
    edge = begin + lane
    valid = edge < nnz
    run = tl.load(ordinals + edge, valid, 0).to(tl.int32)
    chunk_start = tile.to(tl.int64) * 2 if HAS_LIMITS else tile
    if ORDERED and HAS_LIMITS:
        limits = tl.load(chunk_starts + chunk_start + 1)
        valid = valid & (run >= (limits & 1)) & (run < (limits >> 1))
    following = tl.load(ordinals + edge + 1, edge + 1 < nnz, 0).to(tl.int32)
    column = tl.load(columns + edge, valid, 0).to(tl.int64)
    sparse = tl.load(values + edge, valid, 0).to(tl.float32)
    if FEATURE_TILE == 1:
        feature_value = tl.load(dense + column * DENSE_PITCH + feature, valid, 0).to(tl.float32)
        _, partial = tl.associative_scan((run, sparse * feature_value), 0, _join_segments)
    else:
        feature_value = tl.load(dense + column[:, None] * DENSE_PITCH + feature[None, :],
                                valid[:, None] & (feature[None, :] < WIDTH), 0).to(tl.float32)
        tag = tl.broadcast_to(run[:, None], (BLOCK, FEATURE_TILE))
        _, partial = tl.associative_scan((tag, sparse[:, None] * feature_value), 0, _join_segments)
    last = valid & ((lane == BLOCK - 1) | (edge + 1 == nnz) | (following != run))
    row_base = tl.load(chunk_starts + chunk_start)
    row = tl.load(rows + row_base + run, last, 0).to(tl.int64)
    if ORDERED:
        if not HAS_LIMITS:
            start = tl.load(offsets + row, last, 0)
            stop = tl.load(offsets + row + 1, last, 0)
            last = last & (start >= begin) & (stop <= begin + BLOCK)
        if FEATURE_TILE == 1:
            tl.store(out + row * WIDTH + feature, partial, last)
        else:
            tl.store(out + row[:, None] * WIDTH + feature[None, :], partial,
                     last[:, None] & (feature[None, :] < WIDTH))
    else:
        tl.static_assert(FEATURE_TILE == 1)
        tl.atomic_add(out + row * WIDTH + feature, partial, last, sem="relaxed")


@triton.jit
def _complete_split_row(offsets, columns, values, dense, out, split_rows, index, feature, lane,
                        WIDTH: tl.constexpr, BLOCK: tl.constexpr, FEATURE_TILE: tl.constexpr,
                        DENSE_PITCH: tl.constexpr):
    row = tl.load(split_rows + index).to(tl.int64)
    start = tl.load(offsets + row).to(tl.int64)
    stop = tl.load(offsets + row + 1).to(tl.int64)
    if FEATURE_TILE == 1:
        accumulator = tl.full((BLOCK,), 0.0, tl.float32)
    else:
        accumulator = tl.full((BLOCK, FEATURE_TILE), 0.0, tl.float32)
    for entry in range(start, stop, BLOCK):
        edge = entry + lane
        valid = edge < stop
        column = tl.load(columns + edge, valid, 0).to(tl.int64)
        sparse = tl.load(values + edge, valid, 0).to(tl.float32)
        if FEATURE_TILE == 1:
            feature_value = tl.load(dense + column * DENSE_PITCH + feature, valid, 0).to(tl.float32)
            accumulator += sparse * feature_value
        else:
            feature_value = tl.load(dense + column[:, None] * DENSE_PITCH + feature[None, :],
                                    valid[:, None] & (feature[None, :] < WIDTH), 0).to(tl.float32)
            accumulator += sparse[:, None] * feature_value
    if FEATURE_TILE == 1:
        tl.store(out + row * WIDTH + feature, tl.sum(accumulator, 0))
    else:
        tl.store(out + row * WIDTH + feature, tl.sum(accumulator, 0), feature < WIDTH)


@triton.jit
def _compact_spmm(ordinals, rows, chunk_starts, split_rows, empty_rows, offsets, columns, values,
                  dense, out, nnz, edge_tiles, split_count, empty_count,
                  WIDTH: tl.constexpr, BLOCK: tl.constexpr, ORDERED: tl.constexpr,
                  EMPTY_BITMAP: tl.constexpr, HAS_LIMITS: tl.constexpr, FEATURE_TILE: tl.constexpr,
                  DENSE_PITCH: tl.constexpr):
    tile = tl.program_id(0)
    if FEATURE_TILE == 1:
        feature = tl.program_id(1)
    else:
        feature = tl.program_id(1) * FEATURE_TILE + tl.arange(0, FEATURE_TILE)
    lane = tl.arange(0, BLOCK)
    if ORDERED:
        if tile < edge_tiles:
            _compact_chunk(ordinals, rows, chunk_starts, offsets, columns, values, dense, out,
                           tile, feature, lane, nnz, WIDTH, BLOCK, True, HAS_LIMITS, FEATURE_TILE, DENSE_PITCH)
        elif tile < edge_tiles + split_count:
            _complete_split_row(offsets, columns, values, dense, out, split_rows, tile - edge_tiles,
                                feature, lane, WIDTH, BLOCK, FEATURE_TILE, DENSE_PITCH)
        else:
            empty_tile = (tile - edge_tiles - split_count).to(tl.int64)
            if EMPTY_BITMAP:
                record = empty_rows + empty_tile * (BLOCK // 32 + 1)
                base = tl.load(record).to(tl.int64) * BLOCK
                word = tl.load(record + 1 + lane // 32).to(tl.uint32)
                valid = ((word >> (lane % 32)) & 1) != 0
                row = base + lane
            else:
                index = empty_tile * BLOCK + lane
                valid = index < empty_count
                row = tl.load(empty_rows + index, valid, 0).to(tl.int64)
            if FEATURE_TILE == 1:
                tl.store(out + row * WIDTH + feature, 0.0, valid)
            else:
                tl.store(out + row[:, None] * WIDTH + feature[None, :], 0.0,
                         valid[:, None] & (feature[None, :] < WIDTH))
    else:
        _compact_chunk(ordinals, rows, chunk_starts, offsets, columns, values, dense, out,
                       tile, feature, lane, nnz, WIDTH, BLOCK, False, HAS_LIMITS, FEATURE_TILE, DENSE_PITCH)


def _launch_edge_grid_spmm(plan, offsets, columns, values, dense, out, *, ordered, feature_tile=1):
    edge_tiles = plan.chunk_starts.shape[0]
    split_count = plan.split_rows.numel()
    bitmap = plan.empty_rows.ndim == 2
    empty_count = plan.empty_rows.shape[0]
    width = dense.shape[1]
    block = plan.block
    tiles = edge_tiles
    if ordered:
        tiles += split_count + (empty_count if bitmap else triton.cdiv(empty_count, block))
    else:
        out.zero_()
    if tiles and width:
        with torch.cuda.device(dense.device):
            _compact_spmm[(tiles, triton.cdiv(width, feature_tile))](
                *plan[:5], offsets, columns, values, dense, out, columns.numel(), edge_tiles, split_count, empty_count,
                width, block, ordered, ordered and bitmap, plan.chunk_starts.ndim == 2, feature_tile,
                dense.stride(0), num_warps=4,
            )
    return out


def edge_grid_csr_spmm(offsets, columns, values, dense, plan, *, out=None, feature_tile=1):
    """Multiply a fixed CSR mask by one to four consecutive dense features.

    Use a plan built from the same offsets and moved to the input device.
    The offsets must stay fixed. Values, columns and dense features can change
    in their existing buffers between CUDA Graph replays. Each row is written
    exactly once with deterministic FP32 accumulation.
    Use feature_tile=2 or 4 to process multiple features in each CTA.
    Dense rows may have padding between them.
    """
    floating = (torch.float16, torch.bfloat16, torch.float32)
    inputs = offsets, columns, values, dense
    if (offsets.ndim != 1 or offsets.dtype != torch.int32 or not offsets.numel()
            or columns.ndim != 1 or columns.dtype not in _CSR_COLUMN_DTYPES
            or values.shape != columns.shape or values.dtype not in floating
            or dense.ndim != 2 or not 1 <= dense.shape[1] <= 4 or dense.dtype not in floating
            or not dense.is_cuda or not _has_pitched_rows(dense) or dense.requires_grad
            or any(t.device != dense.device or not t.is_contiguous() or t.is_neg() or t.requires_grad
                   for t in inputs[:3])):
        raise ValueError("Expected contiguous CUDA CSR tensors and one to four row-major dense features")
    rows, width = offsets.numel() - 1, dense.shape[1]
    if type(feature_tile) is not int or feature_tile not in (1, 2, 4):
        raise ValueError("Expected a feature tile of 1, 2 or 4")
    if feature_tile > width:
        feature_tile = triton.next_power_of_2(width)
    if (not isinstance(plan, EdgeGridRows) or plan.row_count != rows or plan.block not in (128, 256)
            or plan.ordinals.numel() != columns.numel()
            or not (plan.chunk_starts.ndim == 1
                    or (plan.chunk_starts.ndim == 2 and plan.chunk_starts.shape[1] == 2))
            or plan.chunk_starts.shape[0] != triton.cdiv(columns.numel(), plan.block)
            or not (plan.empty_rows.ndim == 1
                    or (plan.empty_rows.ndim == 2 and plan.empty_rows.shape[1] == plan.block // 32 + 1))
            or any(t.ndim != 1 for t in (plan.ordinals, plan.rows, plan.split_rows))
            or any(t.device != dense.device or not t.is_contiguous()
                   or t.is_neg() or t.dtype != dtype
                   for t, dtype in zip(plan[:5], (torch.uint8, *(torch.int32,) * 4), strict=True))):
        raise ValueError("Expected a matching CUDA edge-grid row plan")
    if out is None:
        out = dense.new_empty((rows, width), dtype=torch.float32)
    elif (not isinstance(out, torch.Tensor) or out.shape != (rows, width) or out.device != dense.device
          or out.dtype != torch.float32 or not out.is_contiguous() or out.is_neg() or out.requires_grad
          or any(_storage_alias(out, t) for t in (*inputs, *plan[:5]))):
        raise ValueError("Expected a contiguous non-aliasing FP32 output")
    return _launch_edge_grid_spmm(plan, offsets, columns, values, dense, out, ordered=True, feature_tile=feature_tile)
