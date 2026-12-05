"""Experimental Tensor Core tiles for locally overlapping CSR rows."""

from functools import partial
from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias
from torch_gpu_optimization.sparse.spmm.sparse_spmm import _fill_empty_run_tile, _CSR_COLUMN_DTYPES, _compute_spmm_tile, _spmm_epilogue, _store_spmm_zeros
from torch_gpu_optimization.sparse.spmm.sparse_spmm_packed import _packed_short_channel


class SpMMTiles(NamedTuple):
    bases: torch.Tensor
    neighbors: torch.Tensor
    mapping: torch.Tensor
    residual: torch.Tensor
    tile_rows: torch.Tensor
    empty_rows: torch.Tensor

    def to(self, device):
        return SpMMTiles(*(tensor.to(device) for tensor in self))


class KBucketedSpMM(NamedTuple):
    tiles: SpMMTiles
    count16: int
    count32: int

    def to(self, device):
        return self._replace(tiles=self.tiles.to(device))


class PackedResidualSpMM(NamedTuple):
    tiles: SpMMTiles | KBucketedSpMM
    short_count: int
    max_short: int
    rows_per_cta: int
    nnz: int

    def to(self, device):
        return self._replace(tiles=self.tiles.to(device))


def _rows_by_frequent_neighbor(bounds, columns):
    """Order eligible rows by their first most frequent neighbor."""
    degrees = np.diff(bounds)
    candidates = np.flatnonzero((degrees > 0) & (degrees <= 64))
    if not candidates.size:
        return candidates
    if int(columns.max()) < columns.size:
        frequency = np.bincount(columns).astype(np.int32)[columns]
    else:
        _, inverse, counts = np.unique(columns, return_inverse=True, return_counts=True)
        frequency = counts.astype(np.int32)[inverse]
    nonempty = degrees > 0
    highest = np.maximum.reduceat(frequency, bounds[:-1][nonempty])
    # Search the matching positions in CSR order so ties retain the first entry.
    matches = np.flatnonzero(frequency == np.repeat(highest, degrees[nonempty]))
    anchors = columns[matches[np.searchsorted(matches, bounds[candidates])]]
    return candidates[np.argsort(anchors, kind="stable")]


def _cluster_row_windows(bounds, columns):
    """Pack eligible rows in frequent-neighbor order within bounded unions."""
    current = []
    union = set()
    for row in _rows_by_frequent_neighbor(bounds, columns):
        neighbors = set(columns[bounds[row]:bounds[row + 1]].tolist())
        if len(current) == 16:
            yield np.asarray(current, dtype=np.int32), union
            current, union = [row], neighbors
            continue
        combined = union | neighbors
        if len(combined) > 64:
            yield np.asarray(current, dtype=np.int32), union
            current, union = [row], neighbors
        else:
            current.append(row)
            union = combined
    if current:
        yield np.asarray(current, dtype=np.int32), union


def make_spmm_tiles(offsets, columns, *, minimum=0.25, cluster=False, compact=False):
    """Prepare fixed row windows with at most 64 neighbors.

    Compact maps store signed byte offsets relative to each CSR row start.
    """
    if (offsets.device.type != "cpu" or columns.device.type != "cpu"
            or offsets.dtype != torch.int32 or columns.dtype != torch.int32
            or offsets.ndim != 1 or columns.ndim != 1 or not offsets.numel()
            or not 0 < minimum <= 1):
        raise ValueError("Expected CPU CSR arrays and an occupancy threshold")
    bounds, cols = offsets.numpy(), columns.numpy()
    if bounds[0] != 0 or bounds[-1] != len(cols) or np.any(bounds[1:] < bounds[:-1]) or np.any(cols < 0):
        raise ValueError("Invalid CSR indices")
    bases, neighbors, maps, tile_rows = [], [], [], []
    rows = len(bounds) - 1
    windows = (_cluster_row_windows(bounds, cols) if cluster else
               ((np.arange(first, min(first + 16, rows), dtype=np.int32), None) for first in range(0, rows, 16)))
    tiled = np.zeros(rows, dtype=bool)
    mapping_dtype = np.int8 if compact else np.int32
    for group, known_keys in windows:
        starts, stops = bounds[group], bounds[group + 1]
        lengths = stops - starts
        entries = lengths.sum()
        if entries < minimum * 16 * 64:
            continue
        local_rows = np.repeat(np.arange(group.size), lengths)
        if known_keys is not None:
            local_starts = lengths.cumsum(dtype=np.int32) - lengths
            edge_ids = np.arange(entries, dtype=np.int32) + (starts - local_starts)[local_rows]
            tile_cols = cols[edge_ids]
            unique = np.asarray(sorted(known_keys), dtype=np.int32)
            inverse = np.searchsorted(unique, tile_cols)
        else:
            edge_ids = np.arange(starts[0], stops[-1], dtype=np.int32)
            tile_cols = cols[edge_ids]
            unique, inverse = np.unique(tile_cols, return_inverse=True)
            if unique.size > 64:
                continue
        if np.any((local_rows[1:] == local_rows[:-1]) & (tile_cols[1:] <= tile_cols[:-1])):
            raise ValueError("Tiled rows require sorted distinct columns")
        mapping = np.full((16, 64), -1, dtype=mapping_dtype)
        mapping[local_rows, inverse] = edge_ids - starts[local_rows] if compact else edge_ids
        neighbor = np.full(64, -1, dtype=np.int32)
        neighbor[:unique.size] = unique
        bases.append(group[0])
        neighbors.append(neighbor)
        maps.append(mapping)
        tiled[group] = True
        if cluster:
            tile_row = np.full(16, -1, dtype=np.int32)
            tile_row[:group.size] = group
            tile_rows.append(tile_row)
    residual = np.flatnonzero(~tiled).astype(np.int32)
    return SpMMTiles(torch.tensor(bases, dtype=torch.int32),
                     torch.from_numpy(np.asarray(neighbors, dtype=np.int32).reshape(-1, 64)),
                     torch.from_numpy(np.asarray(maps, dtype=mapping_dtype).reshape(-1, 16, 64)),
                     torch.from_numpy(residual),
                     torch.from_numpy(np.asarray(tile_rows, dtype=np.int32).reshape(-1, 16)),
                     torch.empty(0, dtype=torch.int32))


def group_empty_spmm_rows(offsets, plan):
    """Split the residual rows of a matching CPU plan into compute and fill."""
    if (offsets.device.type != "cpu" or offsets.dtype != torch.int32 or offsets.ndim != 1
            or plan.residual.device.type != "cpu"):
        raise ValueError("Expected CPU CSR offsets and a matching CPU SpMM plan")
    empty = offsets[plan.residual] == offsets[plan.residual + 1]
    return plan._replace(residual=plan.residual[~empty],
                         empty_rows=torch.cat((plan.empty_rows, plan.residual[empty])))


def bucket_spmm_tile_k(plan):
    """Trim a CPU tile plan's K padding to 16, 32 or 64 columns.

    Use after residual row packing, if requested, and before preparing
    the weights. All bins share the same CSR input and output row mapping.
    """
    packed = plan if isinstance(plan, PackedResidualSpMM) else None
    tiles = packed.tiles if packed is not None else plan
    if (not isinstance(tiles, SpMMTiles) or tiles.neighbors.device.type != "cpu"
            or tiles.neighbors.shape != (tiles.bases.numel(), 64)
            or tiles.mapping.shape != (tiles.bases.numel(), 16, 64)):
        raise ValueError("Expected a fixed-width CPU SpMM tile plan")
    ids16 = (tiles.neighbors[:, 16] < 0).nonzero().flatten()
    ids32 = ((tiles.neighbors[:, 16] >= 0) & (tiles.neighbors[:, 32] < 0)).nonzero().flatten()
    if not (len(ids16) or len(ids32)):
        bucketed = KBucketedSpMM(tiles._replace(neighbors=tiles.neighbors.flatten(), mapping=tiles.mapping.flatten()),
                                 0, 0)
        return packed._replace(tiles=bucketed) if packed is not None else bucketed
    ids64 = (tiles.neighbors[:, 32] >= 0).nonzero().flatten()
    groups = ((ids16, 16), (ids32, 32), (ids64, 64))
    order = torch.cat((ids16, ids32, ids64))
    buckets = tiles._replace(
        bases=tiles.bases[order],
        neighbors=torch.cat([tiles.neighbors[ids, :k].reshape(-1) for ids, k in groups]),
        mapping=torch.cat([tiles.mapping[ids, :, :k].reshape(-1) for ids, k in groups]),
        tile_rows=tiles.tile_rows[order] if tiles.tile_rows.numel() else tiles.tile_rows,
    )
    bucketed = KBucketedSpMM(buckets, len(ids16), len(ids32))
    return packed._replace(tiles=bucketed) if packed is not None else bucketed


def _spmm_tile_shapes_match(plan, buckets):
    windows = plan.bases.numel()
    if buckets is None:
        return plan.neighbors.shape == (windows, 64) and plan.mapping.shape == (windows, 16, 64)
    _, count16, count32 = buckets
    if (type(count16) is not int or type(count32) is not int
            or not 0 <= count16 <= windows or not 0 <= count32 <= windows - count16):
        return False
    slots = windows * 64 - count16 * 48 - count32 * 32
    return plan.neighbors.shape == (slots,) and plan.mapping.shape == (16 * slots,)


def _spmm_uniform_k(buckets, windows):
    if buckets is None or not (buckets.count16 or buckets.count32):
        return 64
    if buckets.count16 == windows:
        return 16
    if buckets.count32 == windows:
        return 32
    return 0


def pack_spmm_residual_rows(offsets, plan, *, max_short=8, rows_per_cta=4):
    """Reorder a CPU hybrid plan's residual IDs by degree and remove empty rows."""
    if (type(max_short) is not int or max_short not in (2, 4, 8, 16)
            or type(rows_per_cta) is not int or rows_per_cta not in (2, 4, 8)):
        raise ValueError("Unsupported residual row packing")
    if not offsets.numel():
        raise ValueError("Expected CSR offsets with a terminal entry")
    plan = group_empty_spmm_rows(offsets, plan)
    degrees = offsets[plan.residual + 1] - offsets[plan.residual]
    short = degrees <= max_short
    short_rows = plan.residual[short]
    reordered = plan._replace(residual=torch.cat((short_rows, plan.residual[~short])))
    return PackedResidualSpMM(reordered, short_rows.numel(), max_short, rows_per_cta, offsets[-1].item())


@triton.jit
def _spmm_bucket_offset(tile, count16, count32, TILE_K: tl.constexpr):
    if TILE_K == 16:
        return tile * 16
    elif TILE_K == 32:
        return tile * 32 - tl.cast(count16, tl.int64) * 16
    else:
        return tile * 64 - tl.cast(count16, tl.int64) * 48 - tl.cast(count32, tl.int64) * 32


@triton.jit
def _pack_spmm_tile(tile, slot, offsets, values, bases, mapping, weights, tile_rows,
                    M: tl.constexpr, COMPACT: tl.constexpr, TILE_K: tl.constexpr):
    lanes = tl.arange(0, 16 * TILE_K)
    position = slot * 16 + lanes
    edge = tl.load(mapping + position)
    valid = edge >= 0
    if COMPACT:
        row = lanes // TILE_K
        if tile_rows is None:
            row += tl.load(bases + tile)
        else:
            row = tl.load(tile_rows + tile * 16 + row)
        start = tl.load(offsets + row, (row >= 0) & (row < M), 0).to(tl.int64)
        edge = start + edge
    tl.store(weights + position, tl.load(values + edge, valid, 0))


@triton.jit
def _pack_spmm_weights(offsets, values, bases, mapping, weights, tile_rows, count16, count32,
                       M: tl.constexpr, COMPACT: tl.constexpr, UNIFORM_K: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    if UNIFORM_K:
        _pack_spmm_tile(tile, tile * UNIFORM_K, offsets, values, bases, mapping, weights, tile_rows,
                        M, COMPACT, UNIFORM_K)
    else:
        if tile < count16:
            _pack_spmm_tile(tile, _spmm_bucket_offset(tile, count16, count32, 16),
                            offsets, values, bases, mapping, weights, tile_rows, M, COMPACT, 16)
        elif tile < count16 + count32:
            _pack_spmm_tile(tile, _spmm_bucket_offset(tile, count16, count32, 32),
                            offsets, values, bases, mapping, weights, tile_rows, M, COMPACT, 32)
        else:
            _pack_spmm_tile(tile, _spmm_bucket_offset(tile, count16, count32, 64),
                            offsets, values, bases, mapping, weights, tile_rows, M, COMPACT, 64)


def prepare_spmm_weights(offsets, values, plan):
    """Snapshot tile weights from fixed CSR values on the same CUDA device.

    The returned plan shares metadata and replaces the gather indices with
    packed weights. Rebuild it whenever CSR values change, including values
    belonging to residual rows, to keep both branches on one snapshot.
    """
    packed_residual = plan if isinstance(plan, PackedResidualSpMM) else None
    if packed_residual is not None:
        if values.numel() != packed_residual.nnz:
            raise ValueError("Values must match the packed residual plan's CSR entry count")
        plan = packed_residual.tiles
    buckets = plan if isinstance(plan, KBucketedSpMM) else None
    if buckets is not None:
        plan = buckets.tiles
    if (not values.is_cuda or values.ndim != 1 or values.dtype not in (torch.float16, torch.bfloat16)
            or offsets.ndim != 1 or not offsets.numel() or offsets.dtype != torch.int32
            or plan.mapping.dtype not in (torch.int32, torch.int8)
            or plan.bases.dtype != torch.int32 or plan.bases.ndim != 1 or plan.tile_rows.dtype != torch.int32
            or not _spmm_tile_shapes_match(plan, buckets)
            or plan.tile_rows.shape not in ((0, 16), (plan.bases.numel(), 16))
            or any(t.device != values.device or not t.is_contiguous() for t in (offsets, values, *plan))):
        raise ValueError("Expected contiguous CUDA CSR values, offsets and an index plan")
    weights = values.new_empty(plan.mapping.shape)
    if weights.numel():
        with torch.cuda.device(values.device):
            _pack_spmm_weights[(plan.bases.numel(),)](
                offsets, values, plan.bases, plan.mapping, weights,
                plan.tile_rows if plan.tile_rows.numel() else None,
                buckets.count16 if buckets is not None else 0, buckets.count32 if buckets is not None else 0,
                offsets.numel() - 1, plan.mapping.dtype == torch.int8, _spmm_uniform_k(buckets, plan.bases.numel()),
                num_warps=4,
            )
    prepared = plan._replace(mapping=weights)
    if buckets is not None:
        prepared = buckets._replace(tiles=prepared)
    return packed_residual._replace(tiles=prepared) if packed_residual is not None else prepared


@triton.jit
def _spmm_tensor_tile(tile, slot, channel, offsets, values, dense, out, bases, neighbors, mapping, tile_rows,
                      M: tl.constexpr, N: tl.constexpr, COMPACT: tl.constexpr, PREPARED: tl.constexpr,
                      TILE_K: tl.constexpr, BLOCK_N: tl.constexpr, DENSE_STRIDE: tl.constexpr,
                      OUT_STRIDE: tl.constexpr, bias, RELU: tl.constexpr):
    row = tl.arange(0, 16)
    k = tl.arange(0, TILE_K)
    n = channel * BLOCK_N + tl.arange(0, BLOCK_N)
    if tile_rows is None:
        out_row = tl.load(bases + tile).to(tl.int64) + row
    else:
        out_row = tl.load(tile_rows + tile * 16 + row).to(tl.int64)
    position = slot * 16 + row[:, None] * TILE_K + k[None, :]
    col = tl.load(neighbors + slot + k).to(tl.int64)
    if PREPARED:
        a = tl.load(mapping + position)
    else:
        edge = tl.load(mapping + position)
        valid = edge >= 0
        if COMPACT:
            row_start = tl.load(offsets + out_row, (out_row >= 0) & (out_row < M), 0).to(tl.int64)
            edge = row_start[:, None] + edge
        a = tl.load(values + edge, valid, 0)
    b = tl.load(dense + col[:, None] * DENSE_STRIDE + n[None, :],
                (col[:, None] >= 0) & (n[None, :] < N), 0)
    result = tl.dot(a, b)
    shift = tl.load(bias + n, n < N, 0)[None, :] if bias is not None else None
    result = _spmm_epilogue(result, shift, RELU)
    tl.store(out + out_row[:, None] * OUT_STRIDE + n[None, :], result,
             (out_row[:, None] >= 0) & (out_row[:, None] < M) & (n[None, :] < N))


@triton.jit
def _hybrid_channel_tile(pid, channel, offsets, cols, values, dense, out, bases, neighbors, mapping,
                  residual, tile_count, M: tl.constexpr, N: tl.constexpr, tile_rows=None, COMPACT: tl.constexpr = False, PREPARED: tl.constexpr = False,
                  ONLY_TILES: tl.constexpr = False, ONLY_RESIDUAL: tl.constexpr = False,
                  empty_rows=None, empty_count=0, residual_count=0, BLOCK_N: tl.constexpr = 64, DENSE_STRIDE: tl.constexpr = 0, OUT_STRIDE: tl.constexpr = 0, bias=None, RELU: tl.constexpr = False,
                  short_count=0, packed_ctas=0, PACK_ROWS: tl.constexpr = 0, MAX_SHORT: tl.constexpr = 0,
                  count16=0, count32=0, UNIFORM_K: tl.constexpr = 64,
                  LONG_K: tl.constexpr = 0, LONG_MIN_DEGREE: tl.constexpr = 0):
    if ONLY_TILES or (not ONLY_RESIDUAL and pid < tile_count):
        dense_tile = pid.to(tl.int64)
        if UNIFORM_K:
            _spmm_tensor_tile(dense_tile, dense_tile * UNIFORM_K, channel, offsets, values, dense, out, bases,
                              neighbors, mapping, tile_rows, M, N, COMPACT, PREPARED, UNIFORM_K, BLOCK_N,
                              DENSE_STRIDE, OUT_STRIDE, bias, RELU)
        else:
            if dense_tile < count16:
                _spmm_tensor_tile(dense_tile, _spmm_bucket_offset(dense_tile, count16, count32, 16),
                                  channel, offsets, values, dense, out, bases, neighbors, mapping, tile_rows,
                                  M, N, COMPACT, PREPARED, 16, BLOCK_N, DENSE_STRIDE, OUT_STRIDE, bias, RELU)
            elif dense_tile < count16 + count32:
                _spmm_tensor_tile(dense_tile, _spmm_bucket_offset(dense_tile, count16, count32, 32),
                                  channel, offsets, values, dense, out, bases, neighbors, mapping, tile_rows,
                                  M, N, COMPACT, PREPARED, 32, BLOCK_N, DENSE_STRIDE, OUT_STRIDE, bias, RELU)
            else:
                _spmm_tensor_tile(dense_tile, _spmm_bucket_offset(dense_tile, count16, count32, 64),
                                  channel, offsets, values, dense, out, bases, neighbors, mapping, tile_rows,
                                  M, N, COMPACT, PREPARED, 64, BLOCK_N, DENSE_STRIDE, OUT_STRIDE, bias, RELU)
    else:
        index = pid - tile_count
        if PACK_ROWS and index < packed_ctas:
            _packed_short_channel(index, channel, offsets, cols, values, dense, out, residual,
                                  short_count, DENSE_STRIDE, N, PACK_ROWS, MAX_SHORT, BLOCK_N,
                                  OUT_STRIDE, bias, RELU)
        elif empty_rows is not None and index >= residual_count:
            fill = (index - residual_count) * tl.cdiv(N, BLOCK_N) + channel
            _store_spmm_zeros(fill, out, empty_rows, empty_count, N, 16, BLOCK_N, OUT_STRIDE, bias, RELU)
        else:
            if PACK_ROWS:
                index -= packed_ctas
                residual += short_count
            tile = index * tl.cdiv(N, BLOCK_N) + channel
            _compute_spmm_tile(tile, offsets, cols, values, dense, out, None, residual, DENSE_STRIDE,
                               N, BLOCK_N, 8, 0, True, OUT_STRIDE, bias, RELU, LONG_K, LONG_MIN_DEGREE)


@triton.jit
def _hybrid_spmm(offsets, cols, values, dense, out, bases, neighbors, mapping,
                  residual, tile_count, M: tl.constexpr, N: tl.constexpr, tile_rows=None,
                  COMPACT: tl.constexpr = False, PREPARED: tl.constexpr = False,
                  ONLY_TILES: tl.constexpr = False, ONLY_RESIDUAL: tl.constexpr = False,
                  empty_rows=None, empty_count=0, residual_count=0, BLOCK_N: tl.constexpr = 64,
                  DENSE_STRIDE: tl.constexpr = 0, TAIL_N: tl.constexpr = 0, OUT_STRIDE: tl.constexpr = 0, bias=None, RELU: tl.constexpr = False,
                  short_count=0, packed_ctas=0, PACK_ROWS: tl.constexpr = 0, MAX_SHORT: tl.constexpr = 0,
                  count16=0, count32=0, UNIFORM_K: tl.constexpr = 64, work_order=None,
                  LONG_K: tl.constexpr = 0, LONG_MIN_DEGREE: tl.constexpr = 0,
                  run_bounds=None, regular_tasks=0, run_tasks=0, RUN_BLOCK: tl.constexpr = 0,
                  RUN_ALIGNMENT: tl.constexpr = 0):
    pid = tl.program_id(0)
    channel = tl.program_id(1)
    if run_bounds is not None and pid >= regular_tasks:
        run_x = tl.cdiv(run_tasks, tl.cdiv(N, BLOCK_N))
        tile = (pid - regular_tasks).to(tl.int64) + channel.to(tl.int64) * run_x
        if tile < run_tasks:
            _fill_empty_run_tile(tile, run_bounds, out, RUN_BLOCK, RUN_ALIGNMENT)
    else:
        if work_order is not None:
            pid = tl.load(work_order + pid)
        if TAIL_N:
            if channel == N // BLOCK_N:
                _hybrid_channel_tile(pid, N // BLOCK_N * BLOCK_N // TAIL_N, offsets, cols, values, dense, out,
                                     bases, neighbors, mapping, residual, tile_count, M, N, tile_rows,
                                     COMPACT, PREPARED, ONLY_TILES, ONLY_RESIDUAL,
                                     empty_rows, empty_count, residual_count, TAIL_N, DENSE_STRIDE, OUT_STRIDE, bias, RELU,
                                     short_count, packed_ctas, PACK_ROWS, MAX_SHORT, count16, count32, UNIFORM_K,
                                     LONG_K, LONG_MIN_DEGREE)
            else:
                _hybrid_channel_tile(pid, channel, offsets, cols, values, dense, out, bases, neighbors, mapping,
                                     residual, tile_count, M, N, tile_rows, COMPACT, PREPARED,
                                     ONLY_TILES, ONLY_RESIDUAL, empty_rows, empty_count, residual_count,
                                     BLOCK_N, DENSE_STRIDE, OUT_STRIDE, bias, RELU,
                                     short_count, packed_ctas, PACK_ROWS, MAX_SHORT, count16, count32, UNIFORM_K,
                                     LONG_K, LONG_MIN_DEGREE)
        else:
            _hybrid_channel_tile(pid, channel, offsets, cols, values, dense, out, bases, neighbors, mapping,
                                 residual, tile_count, M, N, tile_rows, COMPACT, PREPARED, ONLY_TILES,
                                 ONLY_RESIDUAL, empty_rows, empty_count, residual_count, BLOCK_N, DENSE_STRIDE, OUT_STRIDE, bias, RELU,
                                 short_count, packed_ctas, PACK_ROWS, MAX_SHORT, count16, count32, UNIFORM_K,
                                 LONG_K, LONG_MIN_DEGREE)


def hybrid_spmm(offsets, columns, values, dense, plan, *, num_warps=4, residual_warps=None, block_n=64, small_tail=False, output_alignment=1, bias=None, relu=False,
                output_dtype=torch.float32, out=None, work_order=None, long_row_block_k=0, long_row_min_degree=128,
                _empty_run_fill=None, _bind_launch=False):
    """Multiply finite low-precision operands with FP32 output.

    Supply the unmodified plan prepared from these CSR indices. Columns
    may use int32, uint8 or uint16 and must index the dense operand.
    Values follow CSR order. With a
    prepared plan, values and the prepared weights must represent the same
    fixed CSR values. Supplying residual_warps uses independent launches
    and warp counts for the two disjoint row groups. block_n controls
    the output channel tile for all branches. small_tail optionally uses
    a smaller tile for the final partial channel block. Dense rows may have padding
    between them, with contiguous channels. Output alignment pads rows to
    a multiple of the requested element count while preserving shape. The
    default result is contiguous. An optional FP32 channel bias is added
    before the optional ReLU, including on empty rows. FP16 and BF16
    output options round only on store after FP32 accumulation.
    A plan from pack_spmm_residual_rows groups short residual rows into CTAs.
    A plan from bucket_spmm_tile_k uses a smaller Tensor Core K tile when possible.
    For a combined launch, work_order may be an unmodified GPU permutation
    from make_spmm_work_order for this plan. It maps the first grid axis.
    In a combined launch, long_row_block_k optionally widens the reduction
    tile to 16, 32 or 64 for residual rows of at least long_row_min_degree
    entries. Each row still uses one CTA per output tile and no workspace.
    Different reduction tile sizes can change floating-point rounding.
    Optional out has the requested output alignment and does not alias inputs.
    """
    if _bind_launch and (out is None or residual_warps is not None):
        raise ValueError("Binding requires a combined launch with a preallocated output")
    packed_residual = plan if isinstance(plan, PackedResidualSpMM) else None
    if packed_residual is not None:
        plan = packed_residual.tiles
    buckets = plan if isinstance(plan, KBucketedSpMM) else None
    if buckets is not None:
        plan = buckets.tiles
    if (dense.ndim != 2 or values.shape != columns.shape or columns.ndim != 1
            or offsets.ndim != 1 or not offsets.numel() or not dense.is_cuda
            or offsets.dtype != torch.int32 or columns.dtype not in _CSR_COLUMN_DTYPES
            or dense.dtype not in (torch.float16, torch.bfloat16) or values.dtype != dense.dtype
            or dense.stride(1) != 1 or dense.stride(0) < dense.shape[1]
            or any(t.device != dense.device or not t.is_contiguous() for t in (offsets, columns, values, *plan))
            or plan.mapping.dtype not in (torch.int32, torch.int8, values.dtype)
            or any(t.dtype != torch.int32 for t in (plan.bases, plan.neighbors, plan.residual, plan.tile_rows, plan.empty_rows))):
        raise ValueError("Expected contiguous CUDA CSR inputs, low-precision operands and a matching plan")
    if type(num_warps) is not int or num_warps not in (2, 4):
        raise ValueError("Expected two or four warps")
    if residual_warps is not None and (type(residual_warps) is not int or residual_warps not in (1, 2, 4)):
        raise ValueError("Expected one, two or four residual warps")
    if type(long_row_block_k) is not int or long_row_block_k not in (0, 16, 32, 64):
        raise ValueError("Expected an optional wider residual tile of 16, 32 or 64 entries")
    if long_row_block_k and (residual_warps is not None or type(long_row_min_degree) is not int
                             or not long_row_block_k <= long_row_min_degree <= torch.iinfo(torch.int32).max):
        raise ValueError("Wider residual tiles require a combined launch and a valid minimum row degree")
    if type(block_n) is not int or block_n not in (16, 32, 64, 128):
        raise ValueError("Expected an output tile of 16, 32, 64 or 128 columns")
    rows, width = offsets.numel() - 1, dense.shape[1]
    if type(relu) is not bool or (bias is not None and (
        bias.shape != (width,) or bias.device != dense.device or bias.dtype != torch.float32
        or not bias.is_contiguous()
    )):
        raise ValueError("Expected optional contiguous FP32 channel bias and a boolean relu flag")
    windows = plan.bases.numel()
    if (plan.bases.ndim != 1 or plan.residual.ndim != 1 or plan.empty_rows.ndim != 1
            or not _spmm_tile_shapes_match(plan, buckets)
            or plan.tile_rows.shape not in ((0, 16), (windows, 16))
            or triton.cdiv(width, block_n) > 65535):
        raise ValueError("Invalid row tile plan or output width")
    if type(output_alignment) is not int or output_alignment not in (1, 16, 32):
        raise ValueError("Expected output alignment of 1, 16 or 32 elements")
    if output_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Expected FP32, FP16 or BF16 output dtype")
    residual = plan.residual.numel()
    packing = {}
    if buckets is not None:
        packing.update(count16=buckets.count16, count32=buckets.count32, UNIFORM_K=_spmm_uniform_k(buckets, windows))
    if packed_residual is not None:
        _, short_count, max_short, rows_per_cta, nnz = packed_residual
        if (not 0 <= short_count <= residual or nnz != columns.numel()
                or max_short not in (2, 4, 8, 16) or rows_per_cta not in (2, 4, 8)):
            raise ValueError("Expected a packed residual plan for the input CSR")
        if short_count:
            packed_ctas = triton.cdiv(short_count, rows_per_cta)
            residual += packed_ctas - short_count
            packing.update(short_count=short_count, packed_ctas=packed_ctas,
                           PACK_ROWS=rows_per_cta, MAX_SHORT=max_short)
    empty = plan.empty_rows.numel()
    fill = triton.cdiv(empty, 16)
    if long_row_block_k and plan.residual.numel() > (packed_residual.short_count if packed_residual else 0):
        packing.update(LONG_K=long_row_block_k, LONG_MIN_DEGREE=long_row_min_degree)
    if work_order is not None and (
        residual_warps is not None or not isinstance(work_order, torch.Tensor)
        or work_order.shape != (windows + residual + fill,) or work_order.dtype != torch.int32
        or work_order.device != dense.device or not work_order.is_contiguous()
    ):
        raise ValueError("Expected a contiguous CUDA work order for a combined hybrid SpMM launch")
    out_stride = triton.cdiv(width, output_alignment) * output_alignment
    if out is None:
        result = torch.empty((rows, out_stride), dtype=output_dtype, device=dense.device)
        if out_stride != width:
            result = result[:, :width]
    else:
        inputs = (offsets, columns, values, dense, *plan, bias, work_order)
        if (out.shape != (rows, width) or out.dtype != output_dtype or out.device != dense.device
                or out.requires_grad
                or (out.numel() and ((rows > 1 and out.stride(0) != out_stride)
                                     or (width > 1 and out.stride(1) != 1)))
                or any(x is not None and _storage_alias(out, x) for x in inputs)):
            raise ValueError("Expected a non-aliasing hybrid SpMM output with the requested stride")
        result = out
    if result.numel():
        channels = triton.cdiv(width, block_n)
        tail = width % block_n
        tail_n = max(16, triton.next_power_of_2(tail)) if small_tail and tail else 0
        if tail_n >= block_n:
            tail_n = 0
        empty_rows = plan.empty_rows if empty else None
        operands = (offsets, columns, values, dense, result, plan.bases, plan.neighbors,
                    plan.mapping, plan.residual)
        layout = (rows, width, plan.tile_rows if plan.tile_rows.numel() else None,
                  plan.mapping.dtype == torch.int8, plan.mapping.dtype == values.dtype)
        if residual_warps is None:
            tasks = windows + residual + fill
            if _empty_run_fill is not None:
                bounds, block, alignment = _empty_run_fill
                packing.update(run_bounds=bounds, regular_tasks=tasks, run_tasks=bounds.shape[0],
                               RUN_BLOCK=block, RUN_ALIGNMENT=alignment)
                tasks += triton.cdiv(bounds.shape[0], channels)
            if _bind_launch:
                if not tasks:
                    return lambda: result
                launch = _hybrid_spmm[(tasks, channels)]
                args = (*operands, windows, *layout)
                options = dict(empty_rows=empty_rows, empty_count=empty, residual_count=residual, BLOCK_N=block_n,
                               DENSE_STRIDE=dense.stride(0), TAIL_N=tail_n, OUT_STRIDE=out_stride, bias=bias, RELU=relu,
                               work_order=work_order, num_warps=num_warps, **packing)
                return _bind_hybrid_launch(launch, args, options, result)
            with torch.cuda.device(dense.device):
                _hybrid_spmm[(tasks, channels)](
                    *operands, windows, *layout, empty_rows=empty_rows,
                    empty_count=empty, residual_count=residual, BLOCK_N=block_n, DENSE_STRIDE=dense.stride(0), TAIL_N=tail_n, OUT_STRIDE=out_stride, bias=bias, RELU=relu, work_order=work_order, num_warps=num_warps, **packing,
                )
        else:
            with torch.cuda.device(dense.device):
                if windows:
                    _hybrid_spmm[(windows, channels)](
                        *operands, windows, *layout, ONLY_TILES=True, BLOCK_N=block_n, DENSE_STRIDE=dense.stride(0), TAIL_N=tail_n, OUT_STRIDE=out_stride, bias=bias, RELU=relu, num_warps=num_warps, **packing,
                    )
                if residual or fill:
                    _hybrid_spmm[(residual + fill, channels)](
                        *operands, 0, *layout, ONLY_RESIDUAL=True, empty_rows=empty_rows,
                        empty_count=empty, residual_count=residual, BLOCK_N=block_n, DENSE_STRIDE=dense.stride(0), TAIL_N=tail_n, OUT_STRIDE=out_stride, bias=bias, RELU=relu, num_warps=residual_warps, **packing,
                    )
    return (lambda: result) if _bind_launch else result


def _bind_hybrid_launch(launch, args, options, result):
    launch_fixed = partial(launch, *args, **options)
    device = result.device

    def run():
        with torch.cuda.device(device):
            launch_fixed()
        return result

    return run


def bind_hybrid_spmm(offsets, columns, values, dense, plan, *, out, num_warps=4, block_n=64, small_tail=False,
                     output_alignment=1, bias=None, relu=False, output_dtype=torch.float32, work_order=None,
                     long_row_block_k=0, long_row_min_degree=128):
    """Validate and bind one combined hybrid SpMM launch to fixed buffers.

    Binding does not launch or compile the kernel. The zero-argument callable
    runs on the bound device's current PyTorch stream and returns the same out.
    Warm the callable before CUDA Graph capture. Keep the callable and buffers
    alive through graph replay, and keep tensor shape, stride, dtype, device
    and storage fixed. Dense features and an attached bias may change in place.
    With gathered weights, values may also change in place. Keep CSR indices,
    schedule and prepared weights fixed. Rebind and recapture after replacing
    them. Synchronize uses of the shared output across streams.
    """
    if not isinstance(out, torch.Tensor):
        raise ValueError("Binding hybrid SpMM requires a preallocated output tensor")
    return hybrid_spmm(offsets, columns, values, dense, plan, out=out, num_warps=num_warps,
                       block_n=block_n, small_tail=small_tail, output_alignment=output_alignment,
                       bias=bias, relu=relu, output_dtype=output_dtype, work_order=work_order,
                       long_row_block_k=long_row_block_k, long_row_min_degree=long_row_min_degree,
                       _bind_launch=True)
