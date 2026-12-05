"""Density-based Tensor Core and SIMT dispatch for static CSR sampled dots."""

from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from sparse_sddmm import _sampled_dot


class TilePlan(NamedTuple):
    shape: tuple
    nnz: int
    blocks: torch.Tensor
    mapping: torch.Tensor
    tail_rows: torch.Tensor
    tail_cols: torch.Tensor
    destinations: torch.Tensor
    row_order: torch.Tensor
    col_order: torch.Tensor

    def to(self, device):
        return TilePlan(self.shape, self.nnz, *(tensor.to(device) for tensor in self[2:]))

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self[2:])


def make_hybrid_plan(offsets, cols, shape, *, minimum=128, row_order=None, col_order=None, tail_order="tile"):
    """Partition a CPU CSR pattern into dense 16×16 tiles and sampled edges.

    Tail execution follows first-seen tile order or original CSR order.
    Both schedules store every sample at its original CSR destination.
    """
    if tail_order not in ("tile", "csr"):
        raise ValueError("Expected tail_order='tile' or tail_order='csr'")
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
    logical_cols = indices if col_inverse is None else col_inverse[indices]
    col_tiles = (n + 15) // 16
    keys = (logical_rows.astype(np.int64) // 16) * col_tiles + logical_cols // 16
    tiles, first, groups, counts = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
    dense = np.flatnonzero(counts >= minimum)
    empty = torch.empty(0, dtype=torch.int32)
    if not dense.size:
        return TilePlan((m, n), len(indices), empty.view(0, 2), empty.view(0, 256),
                        torch.from_numpy(rows), cols.contiguous().clone(), empty, empty, empty)

    # Preserve the previous planner's first-seen tile and within-tile edge order.
    dense = dense[np.argsort(first[dense])]
    blocks = np.column_stack((tiles[dense] // col_tiles, tiles[dense] % col_tiles)).astype(np.int32)
    slots = np.full(len(tiles), -1, dtype=np.int32)
    slots[dense] = np.arange(len(dense), dtype=np.int32)
    edge_slots = slots[groups]
    destinations = np.flatnonzero(edge_slots >= 0).astype(np.int32)
    lanes = (logical_rows[destinations] % 16) * 16 + logical_cols[destinations] % 16
    mapping = np.full((len(dense), 256), -1, dtype=np.int32)
    mapping[edge_slots[destinations], lanes] = destinations
    tail = np.flatnonzero(edge_slots < 0).astype(np.int32)
    if tail_order == "tile":
        tail = tail[np.argsort(first[groups[tail]], kind="stable")]
    return TilePlan((m, n), len(indices), torch.from_numpy(blocks), torch.from_numpy(mapping),
                    torch.from_numpy(rows[tail]), torch.from_numpy(indices[tail]), torch.from_numpy(tail),
                    row_order.contiguous().clone() if row_order is not None else empty,
                    col_order.contiguous().clone() if col_order is not None else empty)


def make_row_pairs(plan, *, max_tiles=2):
    """Group tiles sharing a query block, padding 1/2/4-tile entries with -1."""
    return _make_tile_groups(plan, max_tiles, axis=0)


class KeyTileGroups(NamedTuple):
    tile_ids: torch.Tensor

    def to(self, device):
        return KeyTileGroups(self.tile_ids.to(device))


def make_column_groups(plan, *, max_tiles=2):
    """Group tiles sharing a key block, padding 1/2/4-tile entries with -1."""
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
def _compute_tile(a, b, blocks, mapping, out, first, second, third, fourth,
                  M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
                  row_order, col_order, KEY_GROUP: tl.constexpr, KEY_ROW_MAJOR: tl.constexpr):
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
    for block in range(tl.cdiv(K, 32)):
        k = block * 32 + feature
        x = tl.load(a + row[:, None] * K + k[None, :],
                    (row[:, None] < M) & (k[None, :] < K), 0)
        y = tl.load(b + col[:, None] * K + k[None, :],
                    (col[:, None] < N) & (k[None, :] < K), 0)
        if KEY_ROW_MAJOR:
            acc = tl.dot(y, tl.trans(x), acc)
        else:
            acc = tl.dot(x, tl.trans(y), acc)
    if KEY_ROW_MAJOR:
        slot = (col_lane[:, None] % 16) * 16 + axis[None, :]
        dest = tl.load(mapping + tiles[:, None] * 256 + slot) if BN > 16 else tl.load(mapping + tiles * 256 + slot)
    else:
        if KEY_GROUP:
            slot = (col_lane[None, :] % 16) * 16 + axis[:, None]
        else:
            slot = axis[:, None] * 16 + col_lane[None, :] % 16
        dest = tl.load(mapping + tiles * 256 + slot)
    tl.store(out + dest, acc, dest >= 0)


@triton.jit
def _compute_pair_or_single(a, b, blocks, mapping, out, first, second,
                            M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                            row_order, col_order, KEY_GROUP: tl.constexpr, KEY_ROW_MAJOR: tl.constexpr):
    if second >= 0:
        _compute_tile(a, b, blocks, mapping, out, first, second, first, first,
                      M, N, K, 32, row_order, col_order, KEY_GROUP, KEY_ROW_MAJOR)
    else:
        _compute_tile(a, b, blocks, mapping, out, first, first, first, first,
                      M, N, K, 16, row_order, col_order, KEY_GROUP, KEY_ROW_MAJOR)


@triton.jit
def _tile_sddmm(a, b, blocks, mapping, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                row_order=None, col_order=None, pairs=None, GROUP: tl.constexpr = 2,
                KEY_GROUP: tl.constexpr = False, KEY_ROW_MAJOR: tl.constexpr = False):
    tile = tl.program_id(0).to(tl.int64)
    if pairs is None:
        _compute_tile(a, b, blocks, mapping, out, tile, tile, tile, tile,
                      M, N, K, 16, row_order, col_order, KEY_GROUP, KEY_ROW_MAJOR)
    else:
        first = tl.load(pairs + GROUP * tile).to(tl.int64)
        second = tl.load(pairs + GROUP * tile + 1).to(tl.int64)
        if GROUP == 4:
            third = tl.load(pairs + GROUP * tile + 2).to(tl.int64)
            if third >= 0:
                fourth = tl.load(pairs + GROUP * tile + 3).to(tl.int64)
                _compute_tile(a, b, blocks, mapping, out, first, second, third, fourth,
                              M, N, K, 64, row_order, col_order, KEY_GROUP, KEY_ROW_MAJOR)
            else:
                _compute_pair_or_single(a, b, blocks, mapping, out, first, second,
                                        M, N, K, row_order, col_order, KEY_GROUP, KEY_ROW_MAJOR)
        else:
            _compute_pair_or_single(a, b, blocks, mapping, out, first, second,
                                    M, N, K, row_order, col_order, KEY_GROUP, KEY_ROW_MAJOR)


def sampled_dot_hybrid(a, b, plan, *, pairs=None, key_groups=None, key_row_major=False):
    """Sample FP16/BF16 features to FP32 values in the original CSR order.

    Supply a plan from make_hybrid_plan whose index tensors have not been
    modified. Optional pairs or key_groups must be built on the same CPU
    plan with make_row_pairs or make_column_groups, respectively.
    All plan and group tensors must remain unchanged. Key grouping can use
    the conventional query-by-key accumulator via key_row_major.
    """
    if (a.ndim != 2 or b.ndim != 2 or (a.shape[0], b.shape[0]) != plan.shape
            or a.shape[1] != b.shape[1] or not 1 <= a.shape[1] <= 1024
            or not a.is_cuda or b.device != a.device or b.dtype != a.dtype
            or a.dtype not in (torch.float16, torch.bfloat16)
            or not a.is_contiguous() or not b.is_contiguous()
            or any(t.device != a.device or t.dtype != torch.int32 or not t.is_contiguous() for t in plan[2:])):
        raise ValueError("Expected matching CUDA FP16/BF16 features and a CUDA int32 tile plan")
    group_by_key = key_groups is not None
    if type(key_row_major) is not bool or (key_row_major and not group_by_key):
        raise ValueError("Row-major key execution requires a key group schedule")
    if group_by_key:
        if pairs is not None or not isinstance(key_groups, KeyTileGroups):
            raise ValueError("Expected a key group schedule without a row group schedule")
        pairs = key_groups.tile_ids
    tile_count = plan.blocks.shape[0]
    if pairs is not None and (not isinstance(pairs, torch.Tensor) or pairs.ndim != 2
                              or pairs.shape[1] not in (2, 4)
                              or not triton.cdiv(tile_count, pairs.shape[1]) <= pairs.shape[0] <= tile_count
                              or pairs.device != a.device or pairs.dtype != torch.int32
                              or not pairs.is_contiguous()):
        raise ValueError("Expected a CUDA int32 group schedule for the tile plan")
    out = torch.empty(plan.nnz, dtype=torch.float32, device=a.device)
    k = a.shape[1]
    with torch.cuda.device(a.device):
        if tile_count:
            programs = tile_count if pairs is None else pairs.shape[0]
            row_order = plan.row_order if plan.row_order.numel() else None
            col_order = plan.col_order if plan.col_order.numel() else None
            x, y = a, b
            m, n = plan.shape
            if group_by_key:
                x, y = b, a
                m, n = n, m
                row_order, col_order = col_order, row_order
            _tile_sddmm[(programs,)](
                x, y, plan.blocks, plan.mapping, out, m, n, k, row_order, col_order,
                pairs, pairs.shape[1] if pairs is not None else 2, group_by_key, key_row_major,
            )
        nnz_tail = plan.tail_rows.numel()
        if nnz_tail:
            _sampled_dot[(triton.cdiv(nnz_tail, 8),)](
                a, b, plan.tail_rows, plan.tail_cols, out, nnz_tail, k, 8, triton.next_power_of_2(k),
                plan.destinations if plan.destinations.numel() else None,
            )
    return out
