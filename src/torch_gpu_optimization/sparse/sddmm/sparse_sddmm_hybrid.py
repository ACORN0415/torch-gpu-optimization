"""Density-based Tensor Core and SIMT dispatch for static CSR sampled dots."""

from functools import partial
from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from torch_gpu_optimization.linear.linear_splitk import _storage_alias
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import (
    TAIL_DESTINATION_GROUP, TAIL_DESTINATION_LOG2, _compact_columns_for_max, _encode_row_tiles,
    _sampled_dot, _tail_destination,
)
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_column_mapping import (
    _encode_column_bitmap_edges, encode_column_bitmap,
)


TAIL_EDGES = 8


class TilePlan(NamedTuple):
    """Static execution plan with explicit, affine or column-bitmap destinations.

    Mixed affine maps store tile offsets in map_offsets. Column-bitmap maps
    use int64 mapping headers and store the int32 destination stream there.
    """

    shape: tuple
    nnz: int
    blocks: torch.Tensor
    mapping: torch.Tensor
    tail_rows: torch.Tensor
    tail_cols: torch.Tensor
    destinations: torch.Tensor
    row_order: torch.Tensor
    col_order: torch.Tensor
    map_offsets: torch.Tensor | None = None
    tile_columns: torch.Tensor | None = None
    tail_row_bases: torch.Tensor | None = None
    tail_segments: torch.Tensor | None = None
    tail_flat_edges: torch.Tensor | None = None
    tail_destination_bases: torch.Tensor | None = None
    tail_segment_destinations: torch.Tensor | None = None

    def to(self, device):
        return TilePlan(self.shape, self.nnz, *(tensor.to(device) if tensor is not None else None for tensor in self[2:]))

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self[2:] if t is not None)


def _panel_column_order(rows, columns, n, row_panels):
    keys = (rows.astype(np.int64) // 16) * n + columns
    unique, edge_keys, frequency = np.unique(keys, return_inverse=True, return_counts=True)
    panels, keys = np.divmod(unique, n)
    order = np.lexsort((keys, -frequency, panels))
    offsets = np.empty(row_panels + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(np.bincount(panels, minlength=row_panels), out=offsets[1:])
    rank = np.empty(len(unique), dtype=np.int32)
    rank[order] = np.arange(len(unique), dtype=np.int64) - offsets[panels[order]]
    return rank[edge_keys], keys[order], offsets


def make_hybrid_plan(offsets, cols, shape, *, minimum=128, row_order=None,
                     col_order=None, tail_order="tile", compact_mapping=False, bucket_tiles=False,
                     panel_columns=False, compact_tail=False, tail_row_segment_size=0, tail_row_min_run=0,
                     compact_destinations=False, compact_segment_destinations=False, column_bitmap=False):
    """Partition a CPU CSR pattern into dense 16×16 tiles and sampled edges.

    Tail execution follows first-seen tile order or original CSR order.
    Both schedules store every sample at its original CSR destination.
    With compact_mapping, build affine row bases directly where possible.
    With column_bitmap, choose the smallest explicit, affine or column-bitmap
    map and construct only that layout from the CPU CSR edge coordinates.
    With bucket_tiles, count tile IDs directly if there are no more possible
    tile IDs than CSR entries. Larger tile grids use the sorted grouping.
    With panel_columns, group columns by decreasing frequency in each
    16-row panel independently.
    With compact_tail, encode SIMT row tiles and column IDs in narrower types
    where their ranges allow it.
    A nonzero tail_row_segment_size groups consecutive same-row edges into
    bounded segments with one stored row ID per segment.
    With tail_row_min_run, shorter runs share programs in a flat queue and
    longer runs use row segments. Both queues index the same tail columns.
    With compact_destinations, try uint16 CSR scatter deltas after packing
    the tail queues. Use int32 destinations if a group span exceeds uint16
    or the encoding would not reduce the metadata size.
    With compact_segment_destinations, try uint8 deltas relative to a base in
    each segment descriptor and uint16 deltas for the flat queue. Fall back to
    compact_destinations if any segment overflows or the layout is ineligible.
    The segment format must save space against int32. Short segments can use
    more space than fixed groups, so selection between formats may use timing.
    """
    if tail_order not in ("tile", "csr") or type(compact_mapping) is not bool or type(bucket_tiles) is not bool:
        raise ValueError("Expected a valid tail order and boolean planner options")
    if type(panel_columns) is not bool or (panel_columns and col_order is not None):
        raise ValueError("Panel columns require a boolean option and no global column permutation")
    if type(compact_tail) is not bool:
        raise ValueError("Expected a boolean compact_tail option")
    if type(compact_destinations) is not bool or type(compact_segment_destinations) is not bool:
        raise ValueError("Expected boolean compact destination options")
    if type(column_bitmap) is not bool:
        raise ValueError("Expected a boolean column_bitmap option")
    if type(tail_row_segment_size) is not int or tail_row_segment_size not in (0, 8, 16, 32):
        raise ValueError("Expected a supported SIMT row segment size")
    if type(tail_row_min_run) is not int or tail_row_min_run not in (0, 4, 8, 16, 32) or (
        tail_row_min_run and not tail_row_segment_size
    ):
        raise ValueError("Expected a supported SIMT row run threshold with row segmentation")
    m, n = shape
    if (min(m, n) < 0 or max(m, n) > np.iinfo(np.int32).max or not 1 <= minimum <= 256 or offsets.shape != (m + 1,)
            or cols.ndim != 1 or offsets.device.type != "cpu" or cols.device.type != "cpu"
            or offsets.dtype != torch.int32 or cols.dtype != torch.int32):
        raise ValueError("Expected CPU CSR int32 indices, dimensions and a tile threshold")
    bounds, indices = offsets.resolve_neg().numpy(), cols.resolve_neg().numpy()
    if bounds[0] != 0 or bounds[-1] != len(indices) or np.any(bounds[1:] < bounds[:-1]):
        raise ValueError("Invalid CSR offsets")
    rows = np.repeat(np.arange(m, dtype=np.int32), np.diff(bounds))
    if (np.any(indices < 0) or np.any(indices >= n)
            or np.any((rows[1:] == rows[:-1]) & (indices[1:] <= indices[:-1]))):
        raise ValueError("CSR columns must be sorted and distinct within each row")

    def inverse_order(order, count):
        if order is None:
            return None
        if order.shape != (count,) or order.device.type != "cpu" or order.dtype != torch.int32:
            raise ValueError("Expected CPU int32 feature row permutations")
        permutation = order.resolve_neg().numpy()
        positions = np.arange(count, dtype=np.int32)
        if not np.array_equal(np.sort(permutation), positions):
            raise ValueError("Invalid feature row permutation")
        inverse = np.empty_like(positions)
        inverse[permutation] = positions
        return inverse

    row_inverse = inverse_order(row_order, m)
    col_inverse = inverse_order(col_order, n)
    logical_rows = rows if row_inverse is None else row_inverse[rows]
    panel_keys = None
    if panel_columns and len(indices):
        logical_cols, panel_keys, panel_offsets = _panel_column_order(logical_rows, indices, n, (m + 15) // 16)
    else:
        logical_cols = indices if col_inverse is None else col_inverse[indices]
    col_tiles = (n + 15) // 16
    keys = (logical_rows.astype(np.int64) // 16) * col_tiles + logical_cols // 16
    tile_grid_size = ((m + 15) // 16) * col_tiles
    use_buckets = bucket_tiles and 0 < tile_grid_size <= len(keys)
    if use_buckets:
        tiles = None
        groups = keys
        counts = np.bincount(keys, minlength=tile_grid_size)
    else:
        tiles, first, groups, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    dense = np.flatnonzero(counts >= minimum)
    empty = torch.empty(0, dtype=torch.int32)
    if not dense.size:
        plan = TilePlan((m, n), len(indices), empty.view(0, 2), empty.view(0, 256),
                        torch.from_numpy(rows), cols.contiguous().clone(), empty, empty, empty)
        return _prepare_tail(plan, compact_tail, tail_row_segment_size, tail_row_min_run, ordered=True)

    # Preserve first-seen tile order, including the optional tile-ordered tail.
    if use_buckets:
        first = np.full(tile_grid_size, len(keys), dtype=np.int32)
        np.minimum.at(first, keys, np.arange(len(keys), dtype=np.int32))
    dense = dense[np.argsort(first[dense])]
    dense_keys = dense if use_buckets else tiles[dense]
    blocks = np.column_stack((dense_keys // col_tiles, dense_keys % col_tiles)).astype(np.int32)
    tile_columns = None
    if panel_keys is not None:
        panels, column_blocks = blocks.T
        positions = panel_offsets[panels, None] + column_blocks.astype(np.int64)[:, None] * 16 + np.arange(16)
        valid = positions < panel_offsets[panels + 1, None]
        columns = np.full(positions.shape, n, dtype=np.int32)
        columns[valid] = panel_keys[positions[valid]]
        tile_columns = torch.from_numpy(columns)
    slots = np.full(len(counts), -1, dtype=np.int32)
    slots[dense] = np.arange(len(dense), dtype=np.int32)
    edge_slots = slots[groups]
    destinations = np.flatnonzero(edge_slots >= 0).astype(np.int32)
    lanes = (logical_rows[destinations] % 16) * 16 + logical_cols[destinations] % 16
    tile_ids = edge_slots[destinations]
    tile_counts = counts[dense]
    tail = np.flatnonzero(edge_slots < 0).astype(np.int32)
    if tail_order == "tile":
        tail = tail[np.argsort(first[groups[tail]], kind="stable")]

    # The grouping workspace can be large compared with the compact map.
    column_order = col_order.resolve_neg().numpy() if col_order is not None else None
    del keys, tiles, first, groups, counts, dense, dense_keys, slots, edge_slots
    del logical_rows, logical_cols, row_inverse, col_inverse
    mapping, map_offsets = _mapping_from_edges(
        tile_ids, lanes, destinations, tile_counts,
        compact=compact_mapping and tile_columns is None, column_order=column_order, column_blocks=blocks[:, 1],
        column_bitmap=column_bitmap, panel_columns=tile_columns.numpy() if tile_columns is not None else None,
    )
    plan = TilePlan((m, n), len(indices), torch.from_numpy(blocks), mapping,
                    torch.from_numpy(rows[tail]), torch.from_numpy(indices[tail]), torch.from_numpy(tail),
                    row_order.contiguous().clone() if row_order is not None else empty,
                    col_order.contiguous().clone() if col_order is not None else empty, map_offsets, tile_columns)
    if compact_mapping and tile_columns is not None and not column_bitmap:
        plan = compact_tile_mapping(plan)
    plan = _prepare_tail(plan, compact_tail, tail_row_segment_size, tail_row_min_run, ordered=tail_order == "csr")
    if compact_segment_destinations:
        segmented = _compact_segment_destinations(plan)
        if segmented is not None:
            return segmented
    return _compact_tail_destinations(plan) if compact_destinations or compact_segment_destinations else plan


def _destination_deltas(destinations, starts, dtype):
    if not len(starts):
        return np.empty(0, dtype=dtype), np.empty(0, dtype=np.int32)
    bases = np.minimum.reduceat(destinations, starts)
    spans = np.maximum.reduceat(destinations, starts).astype(np.int64) - bases
    if spans.max() > np.iinfo(dtype).max:
        return None

    counts = np.diff(np.r_[starts, len(destinations)])
    offsets = (destinations - np.repeat(bases, counts)).astype(dtype)
    return offsets, bases


def _compact_tail_destinations(plan):
    if not plan.destinations.numel() or plan.tail_flat_edges is not None:
        return plan

    destinations = plan.destinations.numpy()
    flat_count = plan.tail_rows.numel()
    group = TAIL_DESTINATION_GROUP.value
    # Packed queues can jump backwards at the boundary. Reset the groups
    # there and use the minimum destination within each group as its base.
    starts = np.r_[np.arange(0, flat_count, group), np.arange(flat_count, len(destinations), group)]
    encoded_bytes = len(destinations) * np.dtype(np.uint16).itemsize + len(starts) * destinations.itemsize
    if encoded_bytes >= destinations.nbytes:
        return plan
    encoded = _destination_deltas(destinations, starts, np.uint16)
    if encoded is None:
        return plan
    offsets, bases = encoded
    return plan._replace(destinations=torch.from_numpy(offsets), tail_destination_bases=torch.from_numpy(bases))


def _compact_segment_destinations(plan):
    if not plan.destinations.numel() or plan.tail_segments is None or plan.tail_flat_edges is not None:
        return None

    destinations = plan.destinations.numpy()
    segments = plan.tail_segments.numpy()
    flat_count = plan.tail_rows.numel()
    flat_starts = np.arange(0, flat_count, TAIL_DESTINATION_GROUP.value)
    segment_starts = segments[:-1, 1] - flat_count
    segment_nnz = len(destinations) - flat_count
    encoded_bytes = 2 * flat_count + segment_nnz + 4 * (len(flat_starts) + len(segments))
    if encoded_bytes >= destinations.nbytes:
        return None
    segment = _destination_deltas(destinations[flat_count:], segment_starts, np.uint8)
    if segment is None:
        return None
    flat = _destination_deltas(destinations[:flat_count], flat_starts, np.uint16)
    if flat is None:
        return None

    segment_offsets, segment_bases = segment
    flat_offsets, flat_bases = flat
    descriptors = np.empty((len(segments), 3), dtype=np.int32)
    descriptors[:, :2] = segments
    descriptors[:-1, 2] = segment_bases
    descriptors[-1, 2] = 0
    return plan._replace(destinations=torch.from_numpy(flat_offsets), tail_segments=torch.from_numpy(descriptors),
                         tail_destination_bases=torch.from_numpy(flat_bases),
                         tail_segment_destinations=torch.from_numpy(segment_offsets))


def _prepare_tail(plan, compact, segment_size, min_run, *, ordered):
    if not plan.tail_rows.numel() or not (compact or segment_size):
        return plan
    cols = plan.tail_cols
    destinations = plan.destinations
    rows, bases = plan.tail_rows, None
    segments, flat_edges = None, None
    if segment_size:
        segments, flat_edges = _tail_row_segments(rows, segment_size, min_run)
        if segments is not None:
            rows = rows.new_empty(0) if flat_edges is None else rows[flat_edges.long()]
            if flat_edges is not None and destinations.numel():
                # Reuse the existing CSR scatter map to put the flat queue first.
                order, segments = _pack_tail_queues(flat_edges, segments, len(cols))
                cols, destinations = cols[order], destinations[order]
                flat_edges = None
    if compact:
        cols = _compact_columns_for_max(cols, cols.max().item())
        if flat_edges is not None:
            flat_edges = _compact_columns_for_max(flat_edges, flat_edges[-1].item())
    # One or two edges cannot amortize an int32 row base for a uint16 tile.
    # Such a short tail can still use a uint8 or uint16 column vector.
    if compact and rows.numel() > 2:
        rows, bases = _encode_row_tiles(rows, TAIL_EDGES, ordered=ordered)
    return plan._replace(tail_rows=rows, tail_cols=cols, destinations=destinations,
                         tail_row_bases=bases, tail_segments=segments, tail_flat_edges=flat_edges)


def _tail_row_segments(row_ids, segment_size, min_run):
    rows = row_ids.numpy()
    starts = np.r_[0, np.flatnonzero(rows[1:] != rows[:-1]) + 1]
    lengths = np.diff(np.r_[starts, len(rows)])
    eligible = lengths >= min_run
    if not eligible.any():
        return None, None

    flat_edges = None
    if not eligible.all():
        flat_edges = torch.from_numpy(np.flatnonzero(~np.repeat(eligible, lengths)).astype(np.int32))
        starts, lengths = starts[eligible], lengths[eligible]
    counts = (lengths + segment_size - 1) // segment_size
    first = counts.cumsum() - counts
    pos = np.repeat(starts, counts) + (np.arange(counts.sum()) - np.repeat(first, counts)) * segment_size
    if flat_edges is None:
        segments = np.empty((len(pos) + 1, 2), dtype=np.int32)
        segments[:-1, 0] = rows[pos]
        segments[:-1, 1] = pos
        segments[-1] = (-1, len(rows))
    else:
        end = np.minimum(pos + segment_size, np.repeat(starts + lengths, counts))
        segments = np.column_stack((rows[pos], pos, end)).astype(np.int32)
    return torch.from_numpy(segments), flat_edges


def _pack_tail_queues(flat_edges, segments, nnz_tail):
    flat = flat_edges.long()
    selected = torch.ones(nnz_tail, dtype=torch.bool)
    selected[flat] = False
    order = torch.cat((flat, selected.nonzero().flatten()))
    lengths = segments[:, 2] - segments[:, 1]
    starts = lengths.cumsum(0, dtype=torch.int32) - lengths + len(flat)
    packed_segments = torch.empty((len(segments) + 1, 2), dtype=torch.int32)
    packed_segments[:-1, 0] = segments[:, 0]
    packed_segments[:-1, 1] = starts
    packed_segments[-1, 0] = -1
    packed_segments[-1, 1] = nnz_tail
    return order, packed_segments


def _mapping_from_edges(tile_ids, lanes, destinations, counts, *, compact, column_order, column_blocks,
                        column_bitmap=False, panel_columns=None):
    if compact or column_bitmap:
        affine = counts == 256
        if (column_order is not None or panel_columns is not None) and affine.any():
            full = np.flatnonzero(affine)
            if panel_columns is None:
                ordered_blocks = column_order[:len(column_order) // 16 * 16].reshape(-1, 16)
                full_columns = ordered_blocks[column_blocks[full]]
            else:
                full_columns = panel_columns[full]
            gaps = np.diff(full_columns, axis=1)
            affine[full] = (gaps > 0).all(axis=1)
            verify = np.zeros_like(affine)
            verify[full] = affine[full] & (gaps != 1).any(axis=1)
            if verify.any():
                # Ascending but non-consecutive input columns can still have
                # consecutive destinations if the CSR row has no intervening edges.
                check = verify[tile_ids]
                first = check & (lanes % 16 == 0)
                row_bases = np.empty((len(counts), 16), dtype=np.int32)
                row_bases[tile_ids[first], lanes[first] // 16] = destinations[first]
                checked_tiles = tile_ids[check]
                checked_lanes = lanes[check]
                expected = row_bases[checked_tiles, checked_lanes // 16].astype(np.int64) + checked_lanes % 16
                affine[checked_tiles[expected != destinations[check]]] = False
        if affine.all():
            first_col = lanes % 16 == 0
            mapping = np.empty((len(counts), 16), dtype=np.int32)
            mapping[tile_ids[first_col], lanes[first_col] // 16] = destinations[first_col]
            return torch.from_numpy(mapping), None
        mixed = _mixed_mapping_saves_bytes(affine)
        if column_bitmap:
            affine_bytes = len(counts) * 1024
            if mixed:
                affine_bytes += 8 * len(counts) - 960 * np.count_nonzero(affine)
            if 128 * len(counts) + 4 * len(destinations) < affine_bytes:
                return _encode_column_bitmap_edges(tile_ids, lanes, destinations, len(counts))
        if mixed:
            starts, length, offsets = _mixed_mapping_offsets(affine)
            mapping = np.full(length, -1, dtype=np.int32)
            simple = affine[tile_ids]
            write = ~simple | (lanes % 16 == 0)
            positions = starts[tile_ids[write]] + np.where(simple[write], lanes[write] // 16, lanes[write])
            mapping[positions] = destinations[write]
            return torch.from_numpy(mapping), torch.from_numpy(offsets)

    mapping = np.full((len(counts), 256), -1, dtype=np.int32)
    mapping[tile_ids, lanes] = destinations
    return torch.from_numpy(mapping), None


def _mixed_mapping_saves_bytes(affine):
    saved_bytes = (256 - 16) * np.dtype(np.int32).itemsize * np.count_nonzero(affine)
    offset_bytes = len(affine) * np.dtype(np.int64).itemsize
    return saved_bytes > offset_bytes


def _mixed_mapping_offsets(affine):
    lengths = np.where(affine, 16, 256)
    ends = np.cumsum(lengths, dtype=np.int64)
    starts = ends - lengths
    return starts, int(ends[-1]), np.where(affine, -starts - 1, starts)


def compact_tile_mapping(plan):
    """Replace affine CSR destination rows with 16 bases per full tile."""
    if plan.mapping.device.type != "cpu" or plan.map_offsets is not None or plan.mapping.ndim != 2:
        raise ValueError("Expected an uncompressed CPU tile plan")
    if plan.mapping.shape[1] != 256:
        raise ValueError("Expected 256 CSR destinations per tile")
    if not plan.mapping.numel():
        return plan
    mapping = plan.mapping.numpy().reshape(-1, 16, 16)
    bases = mapping[:, :, 0]
    affine = (bases >= 0).all(axis=1) & (np.diff(mapping.astype(np.int64), axis=2) == 1).all(axis=(1, 2))
    if affine.all():
        return plan._replace(mapping=torch.from_numpy(np.ascontiguousarray(bases)))
    if not _mixed_mapping_saves_bytes(affine):
        return plan
    starts, length, offsets = _mixed_mapping_offsets(affine)
    entries = np.empty(length, dtype=np.int32)
    entries[(starts[affine, None] + np.arange(16)).ravel()] = bases[affine].ravel()
    entries[(starts[~affine, None] + np.arange(256)).ravel()] = mapping[~affine].ravel()
    return plan._replace(mapping=torch.from_numpy(entries), map_offsets=torch.from_numpy(offsets))


def compact_column_bitmap_mapping(plan):
    """Choose the smallest destination map for an explicit CPU tile plan."""
    preferred = compact_tile_mapping(plan)
    if not plan.blocks.shape[0]:
        return preferred
    valid = plan.nnz - plan.tail_cols.numel()
    preferred_bytes = preferred.mapping.nbytes
    if preferred.map_offsets is not None:
        preferred_bytes += preferred.map_offsets.nbytes
    if 128 * plan.blocks.shape[0] + 4 * valid >= preferred_bytes:
        return preferred
    encoded = encode_column_bitmap(plan.mapping, expected_valid=valid, nnz=plan.nnz)
    return plan._replace(mapping=encoded.headers, map_offsets=encoded.destinations)


def make_row_pairs(plan, *, max_tiles=2):
    """Group tiles sharing a query block, padding 1/2/4-tile entries with -1."""
    return _make_tile_groups(plan, max_tiles, axis=0)


class KeyTileGroups(NamedTuple):
    tile_ids: torch.Tensor

    def to(self, device):
        return KeyTileGroups(self.tile_ids.to(device))


def make_column_groups(plan, *, max_tiles=2):
    """Group tiles sharing a key block, padding 1/2/4-tile entries with -1."""
    if plan.tile_columns is not None:
        raise ValueError("Panel-local columns do not share a global key block")
    return KeyTileGroups(_make_tile_groups(plan, max_tiles, axis=1))


def _make_tile_groups(plan, max_tiles, axis):
    if type(max_tiles) is not int or max_tiles not in (2, 4) or plan.blocks.device.type != "cpu":
        raise ValueError("Build 2- or 4-tile groups on the CPU tile plan")
    block_ids = plan.blocks[:, axis].numpy()
    order = np.argsort(block_ids, kind="stable")
    if not order.size:
        return torch.empty((0, max_tiles), dtype=torch.int32)
    boundaries = np.flatnonzero(np.diff(block_ids[order])) + 1
    groups = []
    for tiles in np.split(order, boundaries):
        start = 0
        for width in ((4, 2, 1) if max_tiles == 4 else (2, 1)):
            while start + width <= len(tiles):
                groups.append([*tiles[start:start + width], *([-1] * (max_tiles - width))])
                start += width
    return torch.tensor(groups, dtype=torch.int32)


@triton.jit
def _tile_destinations(mapping, offsets, tile, row_lane, col_lane, MAP_KIND: tl.constexpr):
    if MAP_KIND == 2:
        return tl.load(mapping + tile * 16 + row_lane) + col_lane
    elif MAP_KIND == 1:
        code = tl.load(offsets + tile)
        compact = code < 0
        base = tl.load(mapping - code - 1 + row_lane, compact, 0)
        explicit = tl.load(mapping + code + row_lane * 16 + col_lane, ~compact, -1)
        return tl.where(compact, base + col_lane, explicit)
    elif MAP_KIND == 3:
        header = tl.load(mapping + tile * 16 + col_lane)
        mask = header.to(tl.int32) & 0xFFFF
        row_bit = 1 << row_lane
        live = (mask & row_bit) != 0
        rank = libdevice.popc(mask & (row_bit - 1))
        return tl.load(offsets + (header >> 32).to(tl.int32) + rank, live, -1)
    else:
        return tl.load(mapping + tile * 256 + row_lane * 16 + col_lane)


@triton.jit
def _tile_feature_step(a, b, row, col, k, acc, M: tl.constexpr, N: tl.constexpr,
                       K_LIMIT: tl.constexpr, A_PITCH: tl.constexpr, B_PITCH: tl.constexpr,
                       KEY_ROW_MAJOR: tl.constexpr):
    row_valid = row[:, None] < M
    col_valid = col[:, None] < N
    if K_LIMIT is not None:
        feature_valid = k[None, :] < K_LIMIT
        row_valid = row_valid & feature_valid
        col_valid = col_valid & feature_valid
    x = tl.load(a + row[:, None] * A_PITCH + k[None, :], row_valid, 0)
    y = tl.load(b + col[:, None] * B_PITCH + k[None, :], col_valid, 0)
    if KEY_ROW_MAJOR:
        return tl.dot(y, tl.trans(x), acc)
    else:
        return tl.dot(x, tl.trans(y), acc)


@triton.jit
def _compute_tile(a, b, blocks, mapping, map_offsets, out, first, second, third, fourth,
                  M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
                  A_PITCH: tl.constexpr, B_PITCH: tl.constexpr,
                  row_order, col_order, tile_columns, KEY_GROUP: tl.constexpr, KEY_ROW_MAJOR: tl.constexpr, MAP_KIND: tl.constexpr):
    axis = tl.arange(0, 16)
    col_lane = tl.arange(0, BN)
    first_axis: tl.constexpr = 1 if KEY_GROUP else 0
    row = tl.load(blocks + 2 * first + first_axis).to(tl.int64) * 16 + axis
    if BN == 16:
        tiles = first
    elif BN == 32:
        tiles = tl.where(col_lane < 16, first, second)
    else:
        low = tl.where(col_lane < 16, first, second)
        high = tl.where(col_lane < 48, third, fourth)
        tiles = tl.where(col_lane < 32, low, high)
    if tile_columns is not None:
        col = tl.load(tile_columns + tiles * 16 + col_lane % 16).to(tl.int64)
    else:
        col = tl.load(blocks + 2 * tiles + (1 - first_axis)).to(tl.int64) * 16 + col_lane % 16
    if row_order is not None:
        row = tl.load(row_order + row, row < M, M).to(tl.int64)
    if col_order is not None:
        col = tl.load(col_order + col, col < N, N).to(tl.int64)
    feature = tl.arange(0, 32)
    if KEY_ROW_MAJOR:
        acc = tl.zeros((BN, 16), tl.float32)
    else:
        acc = tl.zeros((16, BN), tl.float32)
    peel: tl.constexpr = (A_PITCH != K or B_PITCH != K) and K % 32 != 0 and A_PITCH % 8 == 0 and B_PITCH % 8 == 0
    blocks_k: tl.constexpr = K // 32 if peel else tl.cdiv(K, 32)
    limit: tl.constexpr = None if peel else K
    for block in range(blocks_k):
        k = block * 32 + feature
        acc = _tile_feature_step(a, b, row, col, k, acc, M, N, limit, A_PITCH, B_PITCH, KEY_ROW_MAJOR)
    if peel:
        k = blocks_k * 32 + feature
        acc = _tile_feature_step(a, b, row, col, k, acc, M, N, K, A_PITCH, B_PITCH, KEY_ROW_MAJOR)
    if KEY_ROW_MAJOR:
        tile_ids = tiles[:, None] if BN > 16 else tiles
        dest = _tile_destinations(mapping, map_offsets, tile_ids, col_lane[:, None] % 16,
                                  axis[None, :], MAP_KIND)
    elif KEY_GROUP:
        dest = _tile_destinations(mapping, map_offsets, tiles, col_lane[None, :] % 16,
                                  axis[:, None], MAP_KIND)
    else:
        dest = _tile_destinations(mapping, map_offsets, tiles, axis[:, None],
                                  col_lane[None, :] % 16, MAP_KIND)
    tl.store(out + dest, acc, dest >= 0)


@triton.jit
def _compute_pair_or_single(a, b, blocks, mapping, map_offsets, out, first, second,
                            M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                            A_PITCH: tl.constexpr, B_PITCH: tl.constexpr,
                            row_order, col_order, tile_columns, KEY_GROUP: tl.constexpr, KEY_ROW_MAJOR: tl.constexpr, MAP_KIND: tl.constexpr):
    if second >= 0:
        _compute_tile(a, b, blocks, mapping, map_offsets, out, first, second, first, first,
                      M, N, K, 32, A_PITCH, B_PITCH, row_order, col_order, tile_columns, KEY_GROUP, KEY_ROW_MAJOR, MAP_KIND)
    else:
        _compute_tile(a, b, blocks, mapping, map_offsets, out, first, first, first, first,
                      M, N, K, 16, A_PITCH, B_PITCH, row_order, col_order, tile_columns, KEY_GROUP, KEY_ROW_MAJOR, MAP_KIND)


@triton.jit
def _tile_sddmm(a, b, blocks, mapping, map_offsets, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                A_PITCH: tl.constexpr, B_PITCH: tl.constexpr,
                row_order=None, col_order=None, tile_columns=None, pairs=None, GROUP: tl.constexpr = 2,
                KEY_GROUP: tl.constexpr = False, KEY_ROW_MAJOR: tl.constexpr = False, MAP_KIND: tl.constexpr = 0):
    tile = tl.program_id(0).to(tl.int64)
    if pairs is None:
        _compute_tile(a, b, blocks, mapping, map_offsets, out, tile, tile, tile, tile,
                      M, N, K, 16, A_PITCH, B_PITCH, row_order, col_order, tile_columns, KEY_GROUP, KEY_ROW_MAJOR, MAP_KIND)
    else:
        first = tl.load(pairs + GROUP * tile).to(tl.int64)
        second = tl.load(pairs + GROUP * tile + 1).to(tl.int64)
        if GROUP == 4:
            third = tl.load(pairs + GROUP * tile + 2).to(tl.int64)
            if third >= 0:
                fourth = tl.load(pairs + GROUP * tile + 3).to(tl.int64)
                _compute_tile(a, b, blocks, mapping, map_offsets, out, first, second, third, fourth,
                              M, N, K, 64, A_PITCH, B_PITCH, row_order, col_order, tile_columns,
                              KEY_GROUP, KEY_ROW_MAJOR, MAP_KIND)
            else:
                _compute_pair_or_single(a, b, blocks, mapping, map_offsets, out, first, second,
                                        M, N, K, A_PITCH, B_PITCH, row_order, col_order, tile_columns,
                                        KEY_GROUP, KEY_ROW_MAJOR, MAP_KIND)
        else:
            _compute_pair_or_single(a, b, blocks, mapping, map_offsets, out, first, second,
                                    M, N, K, A_PITCH, B_PITCH, row_order, col_order, tile_columns,
                                    KEY_GROUP, KEY_ROW_MAJOR, MAP_KIND)


@triton.jit
def _segment_dot(keys, col, valid_edge, query, features, K: tl.constexpr, B_PITCH: tl.constexpr):
    key = tl.load(keys + col[:, None] * B_PITCH + features[None, :],
                  valid_edge[:, None] & (features[None, :] < K), 0).to(tl.float32)
    return tl.sum(query[None, :] * key, axis=1)


@triton.jit
def _sampled_dot_row_segments(a, b, cols, segments, out, K: tl.constexpr, E: tl.constexpr, F: tl.constexpr,
                              SUFFIX: tl.constexpr, A_PITCH: tl.constexpr, B_PITCH: tl.constexpr,
                              destinations=None, GAPPED: tl.constexpr = False, program_offset=0,
                              destination_bases=None, destination_origin=0, segment_destinations=None,
                              scale_a=None, scale_b=None):
    tl.static_assert(not GAPPED or segment_destinations is None)
    tl.static_assert((scale_a is None) == (scale_b is None))
    pid = (tl.program_id(0) - program_offset).to(tl.int64)
    stride: tl.constexpr = 3 if GAPPED or segment_destinations is not None else 2
    descriptor = segments + pid * stride
    row = tl.load(descriptor).to(tl.int64)
    start = tl.load(descriptor + 1).to(tl.int64)
    stop = tl.load(descriptor + (2 if GAPPED else stride + 1)).to(tl.int64)
    if segment_destinations is not None:
        segment_base = tl.load(descriptor + 2).to(tl.int64)
    elif destination_bases is not None:
        destination_bases += (tl.cast(destination_origin, tl.int64) + TAIL_DESTINATION_GROUP - 1) >> TAIL_DESTINATION_LOG2
    features = tl.arange(0, F)
    query = tl.load(a + row * A_PITCH + features, features < K, 0).to(tl.float32)
    if scale_a is not None:
        query_scale = tl.load(scale_a + row)
    if SUFFIX:
        suffix_features = F + tl.arange(0, SUFFIX)
        suffix_query = tl.load(a + row * A_PITCH + suffix_features, suffix_features < K, 0).to(tl.float32)
    for step in range(start, stop, E):
        edge = step + tl.arange(0, E)
        valid_edge = edge < stop
        col = tl.load(cols + edge, valid_edge, 0).to(tl.int64)
        value = _segment_dot(b, col, valid_edge, query, features, K, B_PITCH)
        if SUFFIX:
            value += _segment_dot(b, col, valid_edge, suffix_query, suffix_features, K, B_PITCH)
        if scale_a is not None:
            value *= query_scale * tl.load(scale_b + col, valid_edge, 0)
        if segment_destinations is not None:
            delta = tl.load(segment_destinations + (edge - destination_origin), valid_edge, 0).to(tl.int64)
            dst = segment_base + delta
        else:
            dst = _tail_destination(destinations, edge, valid_edge, destination_bases, destination_origin)
        tl.store(out + dst, value, valid_edge)


@triton.jit
def _sampled_dot_selective(a, b, rows, cols, out, nnz_flat, flat_programs, segments,
                           K: tl.constexpr, FLAT_E: tl.constexpr, SEGMENT_E: tl.constexpr,
                           F: tl.constexpr, SUFFIX: tl.constexpr,
                           A_PITCH: tl.constexpr, B_PITCH: tl.constexpr, GAPPED: tl.constexpr,
                           ROW_GROUP: tl.constexpr, destinations, row_bases, edge_indices, destination_bases=None,
                           segment_destinations=None):
    if tl.program_id(0) < flat_programs:
        _sampled_dot(a, b, rows, cols, out, nnz_flat, K, FLAT_E, F, destinations,
                     row_bases=row_bases, ROW_GROUP=ROW_GROUP, SUFFIX=SUFFIX,
                     A_PITCH=A_PITCH, B_PITCH=B_PITCH, edge_indices=edge_indices, destination_bases=destination_bases)
    else:
        _sampled_dot_row_segments(a, b, cols, segments, out, K, SEGMENT_E, F, SUFFIX, A_PITCH, B_PITCH,
                                  destinations, GAPPED, program_offset=flat_programs,
                                  destination_bases=destination_bases, destination_origin=nnz_flat,
                                  segment_destinations=segment_destinations)


@triton.jit
def _tile_and_tail_sddmm(a, b, blocks, mapping, map_offsets, out, tile_programs,
                         rows, cols, nnz_flat, flat_programs, segments,
                         M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                         A_PITCH: tl.constexpr, B_PITCH: tl.constexpr,
                         row_order, col_order, tile_columns, pairs, GROUP: tl.constexpr,
                         KEY_GROUP: tl.constexpr, KEY_ROW_MAJOR: tl.constexpr, MAP_KIND: tl.constexpr,
                         FLAT_E: tl.constexpr, SEGMENT_E: tl.constexpr, F: tl.constexpr, SUFFIX: tl.constexpr,
                         GAPPED: tl.constexpr, ROW_GROUP: tl.constexpr, destinations, row_bases, edge_indices,
                         destination_bases=None, segment_destinations=None):
    pid = tl.program_id(0)
    if pid < tile_programs:
        if KEY_GROUP:
            _tile_sddmm(b, a, blocks, mapping, map_offsets, out, N, M, K, B_PITCH, A_PITCH,
                         col_order, row_order, tile_columns, pairs, GROUP, KEY_GROUP, KEY_ROW_MAJOR, MAP_KIND)
        else:
            _tile_sddmm(a, b, blocks, mapping, map_offsets, out, M, N, K, A_PITCH, B_PITCH,
                         row_order, col_order, tile_columns, pairs, GROUP, KEY_GROUP, KEY_ROW_MAJOR, MAP_KIND)
    elif pid - tile_programs < flat_programs:
        _sampled_dot(a, b, rows, cols, out, nnz_flat, K, FLAT_E, F, destinations,
                     row_bases=row_bases, ROW_GROUP=ROW_GROUP, SUFFIX=SUFFIX,
                     A_PITCH=A_PITCH, B_PITCH=B_PITCH, edge_indices=edge_indices, program_offset=tile_programs,
                     destination_bases=destination_bases)
    elif segments is not None:
        _sampled_dot_row_segments(a, b, cols, segments, out, K, SEGMENT_E, F, SUFFIX, A_PITCH, B_PITCH,
                                  destinations, GAPPED, program_offset=tile_programs + flat_programs,
                                  destination_bases=destination_bases, destination_origin=nnz_flat,
                                  segment_destinations=segment_destinations)


def sampled_dot_hybrid(a, b, plan, *, pairs=None, key_groups=None, key_row_major=False,
                       tail_edges_per_program=TAIL_EDGES, tail_num_warps=4, tail_split_features=False,
                       tail_fuse_queues=False, tail_segment_edges_per_program=None, tail_segment_num_warps=None,
                       out=None, fuse_tile_tail=False, _bind_launch=False):
    """Sample FP16/BF16 features to FP32 values in the original CSR order.

    Supply a plan from make_hybrid_plan whose index tensors have not been
    modified. Optional pairs or key_groups must be built on the same CPU
    plan with make_row_pairs or make_column_groups, respectively.
    All plan and group tensors must remain unchanged. Key grouping can use
    the conventional query-by-key accumulator via key_row_major.
    Tail launch settings reuse the plan's stored edge order and index encoding.
    Segment settings inherit the flat settings when omitted. A fused grid
    with both queues can use different edge tile sizes but shares the warp count.
    Tail feature splitting reduces the power-of-two prefix and remaining
    features separately in the same kernel, with FP32 accumulation.
    Row-pitched features may use separate strides with consecutive columns.
    fuse_tile_tail combines the Tensor Core tiles and active tail queues
    when all of them use four warps. Materialize lazy negation before use.
    Optional out is a contiguous FP32 vector of plan.nnz samples on the same
    device. Its storage must not alias feature, plan or group tensors.
    """
    indices = (plan.blocks, plan.row_order, plan.col_order)
    bitmap_mapping = plan.mapping.dtype == torch.int64
    if (a.ndim != 2 or b.ndim != 2 or (a.shape[0], b.shape[0]) != plan.shape
            or a.shape[1] != b.shape[1] or not 1 <= a.shape[1] <= 1024
            or not a.is_cuda or b.device != a.device or b.dtype != a.dtype
            or a.dtype not in (torch.float16, torch.bfloat16)
            or a.is_neg() or b.is_neg()
            or any(not t.is_contiguous() and (t.stride(1) != 1 or t.stride(0) < t.shape[1]) for t in (a, b))
            or any(t.device != a.device or t.dtype != torch.int32 or not t.is_contiguous() for t in indices)
            or plan.mapping.device != a.device or not plan.mapping.is_contiguous()
            or plan.mapping.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected matching CUDA FP16/BF16 features and a valid CUDA tile plan")
    group_by_key = key_groups is not None
    if type(key_row_major) is not bool or (key_row_major and not group_by_key):
        raise ValueError("Row-major key execution requires a key group schedule")
    if group_by_key:
        if pairs is not None or not isinstance(key_groups, KeyTileGroups):
            raise ValueError("Expected a key group schedule without a row group schedule")
        pairs = key_groups.tile_ids
    tile_count = plan.blocks.shape[0]
    segment_edges = tail_edges_per_program if tail_segment_edges_per_program is None else tail_segment_edges_per_program
    segment_warps = tail_num_warps if tail_segment_num_warps is None else tail_segment_num_warps
    if (type(tail_edges_per_program) is not int or tail_edges_per_program not in (4, 8, 16, 32)
            or type(tail_num_warps) is not int or tail_num_warps not in (1, 2, 4)
            or (tail_segment_edges_per_program is not None and (
                type(segment_edges) is not int or segment_edges not in (4, 8, 16, 32)
            ))
            or (tail_segment_num_warps is not None and (
                type(segment_warps) is not int or segment_warps not in (1, 2, 4)
            ))):
        raise ValueError("Expected a supported SIMT tail edge tile and warp count")
    if type(tail_split_features) is not bool or type(tail_fuse_queues) is not bool or type(fuse_tile_tail) is not bool:
        raise ValueError("Expected boolean tail_split_features and tail_fuse_queues options")
    tail_rows, tail_cols, tail_bases = plan.tail_rows, plan.tail_cols, plan.tail_row_bases
    segments, flat_edges = plan.tail_segments, plan.tail_flat_edges
    nnz_tail = tail_cols.numel()
    nnz_flat = tail_rows.numel()
    destinations = plan.destinations
    destination_bases = plan.tail_destination_bases
    segment_destinations = plan.tail_segment_destinations
    group = TAIL_DESTINATION_GROUP.value
    if destinations.ndim != 1 or destinations.device != a.device or not destinations.is_contiguous():
        raise ValueError("Expected contiguous CUDA CSR tail destinations")
    if segment_destinations is not None:
        if (segments is None or flat_edges is not None or not 0 <= nnz_flat < nnz_tail
                or destinations.shape != (nnz_flat,) or destinations.dtype != torch.uint16
                or destination_bases is None or destination_bases.shape != (triton.cdiv(nnz_flat, group),)
                or destination_bases.dtype != torch.int32 or destination_bases.device != a.device
                or not destination_bases.is_contiguous()
                or segment_destinations.shape != (nnz_tail - nnz_flat,)
                or segment_destinations.dtype != torch.uint8 or segment_destinations.device != a.device
                or not segment_destinations.is_contiguous()):
            raise ValueError("Expected valid compact segment destinations and flat group bases")
    elif (destinations.numel() not in (0, nnz_tail) or (tile_count and destinations.numel() != nnz_tail)
            or (destination_bases is None and destinations.dtype != torch.int32)
            or (destination_bases is not None and (
                not 0 <= nnz_flat <= nnz_tail or not destinations.numel() or flat_edges is not None
                or destinations.dtype != torch.uint16 or destination_bases.dtype != torch.int32
                or destination_bases.device != a.device or not destination_bases.is_contiguous()
                or destination_bases.shape != (triton.cdiv(nnz_flat, group) + triton.cdiv(nnz_tail - nnz_flat, group),)
            ))):
        raise ValueError("Expected valid CSR tail destinations and compact group bases")
    if tail_fuse_queues and segments is not None and nnz_flat and segment_warps != tail_num_warps:
        raise ValueError("A fused SIMT grid requires the same warp count for both queues")
    gapped = flat_edges is not None
    sentinel = 0 if gapped else 1
    descriptor_cols = 3 if gapped or segment_destinations is not None else 2
    if (
        tail_rows.ndim != 1 or tail_cols.ndim != 1
        or any(t.device != a.device or not t.is_contiguous() for t in (tail_rows, tail_cols))
        or tail_cols.dtype not in (torch.int32, torch.uint8, torch.uint16)
        or (segments is None and (gapped or nnz_tail != nnz_flat))
        or (gapped and (
            not 0 < nnz_flat < nnz_tail or flat_edges.shape != tail_rows.shape
            or flat_edges.dtype not in (torch.int32, torch.uint8, torch.uint16)
            or flat_edges.device != a.device or not flat_edges.is_contiguous()
        ))
        or (segments is not None and (
            (not gapped and nnz_flat and segment_destinations is None and destinations.shape != tail_cols.shape)
            or segments.ndim != 2 or segments.shape[1] != descriptor_cols
            or not sentinel < segments.shape[0] <= nnz_tail - nnz_flat + sentinel or segments.dtype != torch.int32
            or segments.device != a.device or not segments.is_contiguous()
        ))
        or (tail_bases is None and tail_rows.dtype != torch.int32)
        or (tail_bases is not None and (
            tail_rows.dtype not in (torch.uint8, torch.uint16)
            or tail_bases.dtype != torch.int32 or tail_bases.device != a.device
            or tail_bases.shape != (triton.cdiv(nnz_flat, TAIL_EDGES),) or not tail_bases.is_contiguous()
        ))
    ):
        raise ValueError("Expected valid SIMT tail indices")
    tile_columns = plan.tile_columns
    if tile_columns is not None and (
        group_by_key or tile_columns.shape != (tile_count, 16) or tile_columns.dtype != torch.int32
        or tile_columns.device != a.device or not tile_columns.is_contiguous() or plan.col_order.numel()
    ):
        raise ValueError("Expected valid panel-local keys without a global key schedule")
    if bitmap_mapping:
        stream = plan.map_offsets
        if (plan.mapping.shape != (tile_count, 16) or stream is None
                or stream.shape != (plan.nnz - nnz_tail,) or stream.dtype != torch.int32
                or stream.device != a.device or not stream.is_contiguous()):
            raise ValueError("Expected valid column-bitmap scatter headers and destination stream")
        map_kind = 3
    elif plan.map_offsets is not None:
        offsets = plan.map_offsets
        if (offsets.shape != (tile_count,) or offsets.dtype != torch.int64
                or offsets.device != a.device or not offsets.is_contiguous() or plan.mapping.ndim != 1):
            raise ValueError("Expected valid mixed CSR mapping metadata")
        map_kind = 1
    elif plan.mapping.shape == (tile_count, 16):
        map_kind = 2
    elif plan.mapping.shape == (tile_count, 256):
        map_kind = 0
    else:
        raise ValueError("Expected a dense or compressed tile mapping")
    if pairs is not None and (not isinstance(pairs, torch.Tensor) or pairs.ndim != 2
                              or pairs.shape[1] not in (2, 4)
                              or not triton.cdiv(tile_count, pairs.shape[1]) <= pairs.shape[0] <= tile_count
                              or pairs.device != a.device or pairs.dtype != torch.int32
                              or not pairs.is_contiguous()):
        raise ValueError("Expected a CUDA int32 group schedule for the tile plan")
    if out is None:
        if _bind_launch:
            raise ValueError("Binding sampled dots requires a preallocated output")
        out = torch.empty(plan.nnz, dtype=torch.float32, device=a.device)
    elif (not isinstance(out, torch.Tensor) or out.layout != torch.strided or out.shape != (plan.nnz,)
          or out.dtype != torch.float32 or out.device != a.device or not out.is_contiguous()
          or out.requires_grad or out.is_neg()
          or any(t is not None and _storage_alias(out, t) for t in (a, b, *plan[2:], pairs))):
        raise ValueError("Expected a non-aliasing contiguous CUDA FP32 CSR output vector")
    if _bind_launch:
        launches = []
    k = a.shape[1]
    a_pitch, b_pitch = (k if t.is_contiguous() else t.stride(0) for t in (a, b))
    if (fuse_tile_tail and tile_count and nnz_tail
            and (not nnz_flat or tail_num_warps == 4) and (segments is None or segment_warps == 4)):
        tile_programs = tile_count if pairs is None else pairs.shape[0]
        flat_programs = triton.cdiv(nnz_flat, tail_edges_per_program)
        segment_programs = 0 if segments is None else segments.shape[0] - sentinel
        programs = tile_programs + flat_programs + segment_programs
        if programs < (1 << 31):
            features = triton.next_power_of_2(k)
            suffix = 0
            if tail_split_features and features != k:
                features //= 2
                suffix = triton.next_power_of_2(k - features)
            launch = _tile_and_tail_sddmm[(programs,)]
            arguments = (
                a, b, plan.blocks, plan.mapping, plan.map_offsets, out, tile_programs,
                tail_rows, tail_cols, nnz_flat, flat_programs, segments, *plan.shape, k, a_pitch, b_pitch,
                plan.row_order if plan.row_order.numel() else None,
                plan.col_order if plan.col_order.numel() else None, tile_columns,
                pairs, pairs.shape[1] if pairs is not None else 2, group_by_key, key_row_major, map_kind,
                tail_edges_per_program, segment_edges, features, suffix, gapped, TAIL_EDGES,
                destinations if destinations.numel() else None, tail_bases, flat_edges, destination_bases,
                segment_destinations,
            )
            if _bind_launch:
                return _bind_sampled_dot_launches((partial(launch, *arguments, num_warps=4),), out)
            with torch.cuda.device(a.device):
                launch(*arguments, num_warps=4)
            return out
    with torch.cuda.device(a.device):
        if tile_count:
            programs = tile_count if pairs is None else pairs.shape[0]
            row_order = plan.row_order if plan.row_order.numel() else None
            col_order = plan.col_order if plan.col_order.numel() else None
            x, y = a, b
            x_pitch, y_pitch = a_pitch, b_pitch
            m, n = plan.shape
            if group_by_key:
                x, y = b, a
                x_pitch, y_pitch = b_pitch, a_pitch
                m, n = n, m
                row_order, col_order = col_order, row_order
            if _bind_launch:
                launches.append(partial(
                    _tile_sddmm[(programs,)],
                    x, y, plan.blocks, plan.mapping, plan.map_offsets, out, m, n, k, x_pitch, y_pitch,
                    row_order, col_order, tile_columns,
                    pairs, pairs.shape[1] if pairs is not None else 2, group_by_key, key_row_major, map_kind,
                ))
            else:
                _tile_sddmm[(programs,)](
                    x, y, plan.blocks, plan.mapping, plan.map_offsets, out, m, n, k, x_pitch, y_pitch,
                    row_order, col_order, tile_columns,
                    pairs, pairs.shape[1] if pairs is not None else 2, group_by_key, key_row_major, map_kind,
                )
        if nnz_tail:
            features = triton.next_power_of_2(k)
            suffix = 0
            if tail_split_features and features != k:
                features //= 2
                suffix = triton.next_power_of_2(k - features)
            destinations = destinations if destinations.numel() else None
            flat_programs = triton.cdiv(nnz_flat, tail_edges_per_program)
            segment_programs = 0 if segments is None else segments.shape[0] - sentinel
            if tail_fuse_queues and flat_programs and segment_programs:
                if _bind_launch:
                    launches.append(partial(
                        _sampled_dot_selective[(flat_programs + segment_programs,)],
                        a, b, tail_rows, tail_cols, out, nnz_flat, flat_programs, segments, k, tail_edges_per_program,
                        segment_edges, features, suffix, a_pitch, b_pitch, gapped, TAIL_EDGES, destinations,
                        tail_bases, flat_edges, destination_bases, segment_destinations, num_warps=tail_num_warps,
                    ))
                else:
                    _sampled_dot_selective[(flat_programs + segment_programs,)](
                        a, b, tail_rows, tail_cols, out, nnz_flat, flat_programs, segments, k, tail_edges_per_program,
                        segment_edges, features, suffix, a_pitch, b_pitch, gapped, TAIL_EDGES, destinations,
                        tail_bases, flat_edges, destination_bases, segment_destinations,
                        num_warps=tail_num_warps,
                    )
            else:
                if flat_programs:
                    if _bind_launch:
                        launches.append(partial(
                            _sampled_dot[(flat_programs,)],
                            a, b, tail_rows, tail_cols, out, nnz_flat, k, tail_edges_per_program, features, destinations,
                            row_bases=tail_bases, ROW_GROUP=TAIL_EDGES, SUFFIX=suffix, A_PITCH=a_pitch, B_PITCH=b_pitch,
                            edge_indices=flat_edges, destination_bases=destination_bases, num_warps=tail_num_warps,
                        ))
                    else:
                        _sampled_dot[(flat_programs,)](
                            a, b, tail_rows, tail_cols, out, nnz_flat, k, tail_edges_per_program, features, destinations,
                            row_bases=tail_bases, ROW_GROUP=TAIL_EDGES, SUFFIX=suffix, A_PITCH=a_pitch, B_PITCH=b_pitch,
                            edge_indices=flat_edges, destination_bases=destination_bases, num_warps=tail_num_warps,
                        )
                if segment_programs:
                    if _bind_launch:
                        launches.append(partial(
                            _sampled_dot_row_segments[(segment_programs,)],
                            a, b, tail_cols, segments, out, k, segment_edges, features, suffix, a_pitch, b_pitch,
                            destinations, GAPPED=gapped, destination_bases=destination_bases,
                            destination_origin=nnz_flat, segment_destinations=segment_destinations,
                            num_warps=segment_warps,
                        ))
                    else:
                        _sampled_dot_row_segments[(segment_programs,)](
                            a, b, tail_cols, segments, out, k, segment_edges, features, suffix, a_pitch, b_pitch,
                            destinations, GAPPED=gapped, destination_bases=destination_bases,
                            destination_origin=nnz_flat, segment_destinations=segment_destinations,
                            num_warps=segment_warps,
                        )
    if _bind_launch:
        return _bind_sampled_dot_launches(tuple(launches), out)
    return out


def _bind_sampled_dot_launches(launches, out):
    if not launches:
        return lambda: out
    device = out.device

    def run():
        with torch.cuda.device(device):
            for launch in launches:
                launch()
        return out

    return run


def bind_sampled_dot_hybrid(a, b, plan, *, out, pairs=None, key_groups=None, key_row_major=False,
                            tail_edges_per_program=TAIL_EDGES, tail_num_warps=4, tail_split_features=False,
                            tail_fuse_queues=False, tail_segment_edges_per_program=None, tail_segment_num_warps=None,
                            fuse_tile_tail=False):
    """Validate and bind the fixed SDDMM launch sequence without launching it.

    The zero-argument callable uses the bound device's current PyTorch stream
    and returns out. Warm it before CUDA Graph capture. Keep the callable and
    buffers alive until queued launches and replays complete. Input features may change in place while
    tensor shapes, strides, dtypes, devices and storage addresses stay fixed.
    Keep plan and group metadata unchanged. Rebind and recapture when any
    fixed buffer changes. Synchronize shared output reuse across streams.
    """
    return sampled_dot_hybrid(a, b, plan, out=out, pairs=pairs, key_groups=key_groups,
                              key_row_major=key_row_major, tail_edges_per_program=tail_edges_per_program,
                              tail_num_warps=tail_num_warps, tail_split_features=tail_split_features,
                              tail_fuse_queues=tail_fuse_queues,
                              tail_segment_edges_per_program=tail_segment_edges_per_program,
                              tail_segment_num_warps=tail_segment_num_warps, fuse_tile_tail=fuse_tile_tail, _bind_launch=True)
