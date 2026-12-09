"""Tensor Core attention for compact CSR windows, with a SIMT remainder."""

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from torch_gpu_optimization.sparse.attention.sparse_row_softmax import (
    RowBuckets, _launch_long_rows, _packed_attention, _validate_attention_output, make_row_buckets,
    sampled_csr_attention,
)
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import _has_pitched_rows


class AttentionWindowPlan(NamedTuple):
    shape: tuple
    covered_edges: int
    tile_groups: tuple
    starts: torch.Tensor
    columns: torch.Tensor
    masks: torch.Tensor
    offsets: torch.Tensor
    remaining: torch.Tensor
    buckets: RowBuckets
    empty_rows: torch.Tensor

    def _tensors(self):
        return (self.starts, self.columns, self.masks, self.offsets, self.remaining,
                self.buckets.row_ids, self.empty_rows, self.buckets.long_slots)

    def to(self, device, *, packed=False, non_blocking=False):
        """Move the plan, optionally using one aligned CPU-to-CUDA copy.

        non_blocking follows Tensor.to semantics. Synchronize before reading
        a non-blocking device-to-host result or consuming it on another stream.
        """
        if packed:
            if torch.device(device).type != "cuda":
                raise ValueError("Packed upload requires a CPU plan and CUDA destination")
            return self.prepare_upload().to(device, non_blocking=non_blocking)
        starts, columns, masks, offsets, remaining, row_ids, empty_rows, long_slots = (
            t.to(device, non_blocking=non_blocking) for t in self._tensors()
        )
        return AttentionWindowPlan(
            self.shape, self.covered_edges, self.tile_groups, starts, columns, masks,
            offsets, remaining, self.buckets._replace(row_ids=row_ids, long_slots=long_slots), empty_rows,
        )

    def prepare_upload(self, *, pin_memory=False):
        """Pack a CPU plan once for repeated, independent CUDA uploads.

        Pinned storage is optional and remains allocated for the lifetime of
        the returned snapshot. The original plan is not retained.
        """
        tensors = self._tensors()
        if any(t.device.type != "cpu" for t in tensors):
            raise ValueError("Packed upload requires a CPU plan")
        layout, total = [], 0
        for tensor in tensors:
            start = triton.cdiv(total, 128) * 128
            size = tensor.numel() * tensor.element_size()
            layout.append((start, size, tensor.dtype, tensor.shape))
            total = start + size
        staged = torch.empty(total, dtype=torch.uint8, device="cpu", pin_memory=pin_memory)
        host_bytes = staged.numpy()
        end = 0
        for (start, size, _, _), tensor in zip(layout, tensors, strict=True):
            host_bytes[end:start] = 0
            end = start + size
            host_bytes[start:end] = tensor.numpy().reshape(-1).view(np.uint8)
        return PackedAttentionWindowUpload(staged, tuple(layout), self.shape, self.covered_edges,
                                           self.tile_groups, self.buckets[:3], self.buckets.bands,
                                           (self.buckets.long_count, self.buckets.long_chunk))

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self._tensors())


class PackedAttentionWindowUpload(NamedTuple):
    """CPU snapshot with read-only storage and an aligned byte layout."""

    storage: torch.Tensor
    layout: tuple
    shape: tuple
    covered_edges: int
    tile_groups: tuple
    bucket_counts: tuple
    bands: tuple
    long_rows: tuple = (0, 0)

    def to(self, device, *, non_blocking=False, out=None):
        """Upload the snapshot, optionally reusing a caller-owned byte buffer.

        With out, the returned plan aliases that buffer. Order consumers after
        the copy and finish using the plan before overwriting the buffer.
        """
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Packed upload requires a CUDA destination")
        if out is None:
            uploaded = self.storage.to(device, non_blocking=non_blocking)
        else:
            if device.index is None:
                device = torch.device("cuda", torch.cuda.current_device())
            if out.device != device:
                raise ValueError("Expected an aligned CUDA byte buffer with the packed snapshot shape")
            self._check_buffer(out)
            uploaded = out.copy_(self.storage, non_blocking=non_blocking)
        return self._plan_from_buffer(uploaded)

    def bind(self, out):
        """Build the device plan views once for repeated uploads to out.

        Call upload before reading the plan. With multiple streams, order each
        upload after prior consumers and each consumer after its upload.
        """
        self._check_buffer(out)
        return BoundAttentionWindowUpload(self.storage, out, self._plan_from_buffer(out))

    def _check_buffer(self, out):
        if (not out.is_cuda or out.dtype != torch.uint8 or out.shape != self.storage.shape
                or not out.is_contiguous() or out.data_ptr() % 128):
            raise ValueError("Expected an aligned CUDA byte buffer with the packed snapshot shape")

    def _plan_from_buffer(self, uploaded):
        starts, columns, masks, offsets, remaining, row_ids, empty_rows, long_slots = (
            uploaded.narrow(0, start, size).view(dtype).reshape(shape)
            for start, size, dtype, shape in self.layout
        )
        buckets = RowBuckets(*self.bucket_counts, row_ids, self.bands, *self.long_rows, long_slots)
        return AttentionWindowPlan(
            self.shape, self.covered_edges, self.tile_groups, starts, columns, masks,
            offsets, remaining, buckets, empty_rows,
        )


class BoundAttentionWindowUpload(NamedTuple):
    """A CPU payload and prebuilt views of its reusable CUDA destination."""

    source: torch.Tensor
    destination: torch.Tensor
    plan: AttentionWindowPlan

    def upload(self, *, non_blocking=False):
        """Refresh the contents of the existing plan on the current stream."""
        self.destination.copy_(self.source, non_blocking=non_blocking)
        return self.plan


def make_attention_window_plan(offsets, columns, shape, *, minimum=128, key_tile=32, adaptive_keys=False, compact_keys=False):
    """Select 16-row windows and optionally compress eligible key IDs.

    Compact key buffers use signed int16 when the selected IDs fit. Padding
    uses -1 in either representation. Residual CSR indices stay int32.
    The plan is built with tensor operations on the device that holds the CSR
    tensors and stays there, so CUDA inputs avoid both the host loop and the
    plan upload. Rows above 1,024 remaining entries are planned as long rows.
    """
    m, n = shape
    if (offsets.shape != (m + 1,) or columns.ndim != 1 or min(m, n) < 0
            or any(t.dtype != torch.int32 for t in (offsets, columns)) or offsets.device != columns.device
            or type(adaptive_keys) is not bool or type(compact_keys) is not bool
            or type(key_tile) is not int or key_tile not in (32, 64, 128)
            or type(minimum) is not int or not 1 <= minimum <= 16 * key_tile):
        raise ValueError("Expected int32 CSR on one device, a supported key tile and a valid edge minimum")
    device = offsets.device
    nnz = columns.numel()
    if (offsets[0].item() != 0 or offsets[-1].item() != nnz or (offsets[1:] < offsets[:-1]).any().item()
            or (nnz and (columns.min().item() < 0 or columns.max().item() >= n))):
        raise ValueError("Invalid CSR structure")
    degree = offsets.diff()
    if nnz > 1:
        # Adjacent entries must increase unless the second one starts a row.
        unordered = columns[1:] <= columns[:-1]
        starts_row = offsets[1:-1].long()
        unordered[starts_row[(starts_row > 0) & (starts_row < nnz)] - 1] = False
        if unordered.any().item():
            raise ValueError("Expected sorted distinct columns in each row")
    empty_rows = degree == 0
    keep = torch.ones(nnz, dtype=torch.bool, device=device)
    sizes = tuple(size for size in (32, 64, 128) if size <= key_tile)
    tile_groups, starts, keys, masks = [], [], [], []
    windows = m // 16
    bounds = offsets[:windows * 16 + 1:16].long()
    edge_counts = bounds.diff()
    # A window needs at least as many distinct keys as its longest row has entries.
    longest = degree[:windows * 16].view(windows, 16).amax(dim=1) if windows else degree[:0]
    candidates = torch.nonzero((edge_counts >= minimum) & (longest <= key_tile), as_tuple=True)[0]
    if candidates.numel():
        lengths = edge_counts[candidates]
        first_edge = lengths.cumsum(0) - lengths
        owner = torch.arange(candidates.numel(), device=device).repeat_interleave(lengths)
        edge = bounds[candidates][owner] + torch.arange(owner.numel(), device=device) - first_edge[owner]
        # Sorting (window, key) pairs yields each window's distinct keys in ascending order.
        distinct, inverse = torch.unique(owner * max(n, 1) + columns[edge], sorted=True, return_inverse=True)
        distinct_owner = distinct // max(n, 1)
        key_counts = torch.bincount(distinct_owner, minlength=candidates.numel())
        first_key = key_counts.cumsum(0) - key_counts
        if adaptive_keys:
            # Smallest power of two holding the distinct keys, at least 32.
            padded = torch.full_like(key_counts, 32)
            for size in sizes[1:]:
                padded[key_counts > size // 2] = size
        else:
            padded = torch.full_like(key_counts, key_tile)
        accepted = key_counts <= key_tile
        edge_row = torch.searchsorted(offsets, edge.int(), right=True) - 1
        key_base = 0
        for size in sizes:
            chosen = accepted & (padded == size)
            count = int(chosen.sum().item())
            if not count:
                continue
            rank = chosen.cumsum(0) - 1
            window_start = candidates[chosen] * 16
            use_key = chosen[distinct_owner]
            key_owner = distinct_owner[use_key]
            group_keys = torch.full((count, size), -1, dtype=torch.int32, device=device)
            group_keys[rank[key_owner], torch.nonzero(use_key, as_tuple=True)[0] - first_key[key_owner]] = (
                distinct[use_key] % max(n, 1)).int()
            use_edge = chosen[owner]
            edge_owner = owner[use_edge]
            lane = inverse[use_edge] - first_key[edge_owner]
            words = size // 32
            word = (rank[edge_owner] * 16 + edge_row[use_edge] - candidates[edge_owner] * 16) * words + lane // 32
            # Columns are distinct within a row, so every bit is set once and a sum is an OR.
            bits = torch.zeros(count * 16 * words, dtype=torch.int64, device=device)
            bits.index_add_(0, word, torch.ones_like(lane) << (lane % 32))
            tile_groups.append((size, count, sum(group[1] for group in tile_groups), key_base))
            key_base += count * size
            starts.append(window_start.int())
            keys.append(group_keys.view(-1))
            masks.append(bits.int())
            keep[edge[use_edge]] = False
            covered = degree[:windows * 16].view(windows, 16)
            covered[candidates[chosen]] = 0
            empty_rows[:windows * 16].view(windows, 16)[candidates[chosen]] = False
    empty = torch.empty(0, dtype=torch.int32, device=device)
    remaining_offsets = torch.cat((degree.new_zeros(1), degree.cumsum(0, dtype=torch.int32)))
    flat_keys = torch.cat(keys) if keys else empty
    if compact_keys and (not flat_keys.numel() or flat_keys.max().item() <= torch.iinfo(torch.int16).max):
        flat_keys = flat_keys.to(torch.int16)
    return AttentionWindowPlan(
        shape, nnz - int(keep.sum().item()), tuple(tile_groups), torch.cat(starts) if starts else empty,
        flat_keys, torch.cat(masks) if masks else empty,
        remaining_offsets, columns[keep], make_row_buckets(remaining_offsets, list_empty_rows=False),
        torch.nonzero(empty_rows, as_tuple=True)[0].int(),
    )


@triton.jit
def _window_qk_step(q, k, row, col, d, qk, D_LIMIT: tl.constexpr,
                     Q_PITCH: tl.constexpr, K_PITCH: tl.constexpr):
    if D_LIMIT is None:
        query = tl.load(q + row[:, None] * Q_PITCH + d[None, :])
        key = tl.load(k + col[:, None] * K_PITCH + d[None, :], col[:, None] >= 0, 0)
    else:
        valid = d[None, :] < D_LIMIT
        query = tl.load(q + row[:, None] * Q_PITCH + d[None, :], valid, 0)
        key = tl.load(k + col[:, None] * K_PITCH + d[None, :], (col[:, None] >= 0) & valid, 0)
    return tl.dot(query, tl.trans(key), qk)


@triton.jit
def _attention_window_values(v, out, row, col, hi, lo, width: tl.constexpr, pitch: tl.constexpr,
                             start: tl.constexpr, tile: tl.constexpr):
    channel = start + tl.arange(0, tile)
    valid = channel[None, :] < width
    value = tl.load(v + col[:, None] * pitch + channel[None, :], (col[:, None] >= 0) & valid, 0)
    result = tl.dot(lo, value)
    result = tl.dot(hi, value, result)
    tl.store(out + row[:, None] * width + channel[None, :], result, valid)


@triton.jit
def _attention_window(q, k, v, starts, columns, masks, out, D: tl.constexpr, W: tl.constexpr,
                      BV: tl.constexpr, KEYS: tl.constexpr, FIRST: tl.constexpr = 0,
                      KEY_BASE: tl.constexpr = 0, PID_OFFSET: tl.constexpr = 0,
                      QK: tl.constexpr = 32, Q_PITCH: tl.constexpr = None, K_PITCH: tl.constexpr = None,
                      PEEL_QK: tl.constexpr = False, V_PITCH: tl.constexpr = None, program=None):
    q_pitch: tl.constexpr = D if Q_PITCH is None else Q_PITCH
    k_pitch: tl.constexpr = D if K_PITCH is None else K_PITCH
    v_pitch: tl.constexpr = W if V_PITCH is None else V_PITCH
    tile = ((tl.program_id(0) if program is None else program) - PID_OFFSET).to(tl.int64)
    lane = tl.arange(0, 16)
    row = tl.load(starts + FIRST + tile).to(tl.int64) + lane
    slot = tl.arange(0, KEYS)
    col = tl.load(columns + KEY_BASE + tile * KEYS + slot).to(tl.int64)
    words = masks + KEY_BASE // 2 + (tile * 16 + lane[:, None]) * (KEYS // 32) + slot[None, :] // 32
    bits = tl.load(words).to(tl.uint32)
    valid = ((bits >> (slot[None, :] % 32)) & 1) != 0
    active = tl.sum(valid.to(tl.int32), axis=1) != 0
    qk = tl.zeros((16, KEYS), tl.float32)
    peel: tl.constexpr = PEEL_QK and D >= QK and D % QK != 0 and q_pitch % 8 == 0 and k_pitch % 8 == 0
    blocks: tl.constexpr = D // QK if peel else tl.cdiv(D, QK)
    limit: tl.constexpr = None if peel else D
    features = tl.arange(0, QK)
    for block in range(blocks):
        qk = _window_qk_step(q, k, row, col, block * QK + features, qk, limit, q_pitch, k_pitch)
    if peel:
        qk = _window_qk_step(q, k, row, col, blocks * QK + features, qk, D, q_pitch, k_pitch)
    score = tl.where(valid, qk * (D ** -0.5), -float("inf"))
    maximum = tl.max(score, axis=1)
    weight = tl.exp(score - tl.where(active, maximum, 0.0)[:, None])
    mass = tl.sum(weight, axis=1)
    probability = weight / tl.where(active, mass, 1.0)[:, None]
    # Retain the BF16 rounding residual for the second Tensor Core product.
    hi = probability.to(tl.bfloat16)
    lo = (probability - hi.to(tl.float32)).to(tl.bfloat16)
    _attention_window_values(v, out, row, col, hi, lo, W, v_pitch, 0, BV)
    if W > BV:
        tail: tl.constexpr = 16 if W - BV <= 16 else (32 if W - BV <= 32 else 64)
        _attention_window_values(v, out, row, col, hi, lo, W, v_pitch, BV, tail)


@triton.jit
def _attention_window_mixed(q, k, v, starts, columns, masks, offsets, remaining, out, rows,
                            row_ends, grid_ends, empty, empty_count, active_grid,
                            WINDOWS: tl.constexpr, TILES: tl.constexpr, LIMIT: tl.constexpr,
                            D: tl.constexpr, F: tl.constexpr, W: tl.constexpr, V: tl.constexpr,
                            BV: tl.constexpr, GROUPS: tl.constexpr, QK: tl.constexpr,
                            Q_PITCH: tl.constexpr, K_PITCH: tl.constexpr, PEEL_QK: tl.constexpr,
                            ONLINE: tl.constexpr, FULL_V: tl.constexpr, V_PITCH: tl.constexpr,
                            HEAVY_COUNT: tl.constexpr, HEAVY_START: tl.constexpr, SHORT_F: tl.constexpr,
                            HEAVY_PLACEMENT: tl.constexpr, INTERLEAVE_SHIFT: tl.constexpr):
    program = tl.program_id(0)
    if HEAVY_COUNT:
        # A remap operates on active CTAs and leaves the empty-row suffix fixed.
        active_end = WINDOWS + active_grid
        if HEAVY_PLACEMENT == "interleave":
            period: tl.constexpr = 1 << INTERLEAVE_SHIFT
            batch = program >> INTERLEAVE_SHIFT
            heavy = (program & (period - 1)) == period - 1
            inserted = tl.where(heavy, WINDOWS + HEAVY_START + batch, program - batch)
            program = tl.where(program < HEAVY_COUNT * period, inserted,
                               tl.where(program < active_end, program - HEAVY_COUNT, program))
        elif HEAVY_PLACEMENT == "after-windows":
            reordered = tl.where(program < WINDOWS + HEAVY_COUNT,
                                 program + HEAVY_START, program - HEAVY_COUNT)
            program = tl.where((WINDOWS <= program) & (program < active_end), reordered, program)
        else:
            program = tl.where(program < HEAVY_COUNT, program + WINDOWS + HEAVY_START,
                               tl.where(program < active_end, program - HEAVY_COUNT, program))
    if program < WINDOWS:
        for group in tl.static_range(len(GROUPS)):
            if ((program >= GROUPS[group][2])
                    & (program < GROUPS[group][2] + GROUPS[group][1])):
                _attention_window(
                    q, k, v, starts, columns, masks, out, D, W, BV, GROUPS[group][0],
                    GROUPS[group][2], GROUPS[group][3], GROUPS[group][2], QK, Q_PITCH, K_PITCH, PEEL_QK, V_PITCH, program,
                )
    else:
        _packed_attention(
            q, k, v, offsets, remaining, out, rows, row_ends, grid_ends,
            TILES, 4, LIMIT, D, F, W, V, D ** -0.5,
            empty, empty_count, active_grid, ONLINE=ONLINE, FULL_V=FULL_V,
            PID_OFFSET=WINDOWS, A_PITCH=Q_PITCH, B_PITCH=K_PITCH, V_PITCH=V_PITCH, program=program, SHORT_F=SHORT_F,
        )


def _launch_attention_windows(q, k, v, out, plan, groups, qk_tile, peel_qk, window_value_tile):
    width = v.shape[1]
    for size, count, first, key_base in groups:
        _attention_window[(count,)](
            q, k, v, plan.starts, plan.columns, plan.masks, out, q.shape[1], width,
            window_value_tile, size, first, key_base,
            QK=qk_tile, Q_PITCH=q.stride(0), K_PITCH=k.stride(0), PEEL_QK=peel_qk,
            V_PITCH=v.stride(0), num_warps=4,
        )


@lru_cache(maxsize=128)
def _mixed_grid_layout(bands, windows, limit, heavy_first_degree, heavy_placement):
    # Launch geometry depends only on integer metadata, so the cache retains no tensors.
    tiles, row_ends, grid_ends = [], [], []
    grid = heavy_start = 0
    for tile, begin, count in bands:
        grid += triton.cdiv(count, 4 if tile <= limit else 1)
        if heavy_first_degree is not None and tile < heavy_first_degree:
            heavy_start = grid
        tiles.append(tile)
        row_ends.append(begin + count)
        grid_ends.append(grid)
    heavy_count = grid - heavy_start if heavy_first_degree is not None else 0
    placement = heavy_placement if heavy_count else "front"
    interleave_shift = 0
    if placement == "interleave":
        light_count = windows + heavy_start
        interleave_shift = (light_count // heavy_count + 1).bit_length() - 1
        if not interleave_shift:
            placement = "front"
    return (tuple(tiles), tuple(row_ends), tuple(grid_ends), grid,
            heavy_count, heavy_start if heavy_count else 0, placement, interleave_shift)


def sampled_csr_attention_hybrid(q, k, v, plan, *, fuse_remainder_fill=True,
                                 single_launch=False, remainder_warps=2, output_dtype=torch.float32,
                                 qk_tile=32, peel_qk=False, remainder_schedule="auto",
                                 heavy_first_degree=None, short_qk_tile=None, heavy_placement="front", out=None,
                                 mixed_key_tile_limit=None, split_window_values=False):
    """Run a window plan with finite BF16 features and FP32 accumulation.

    Store the final output directly in FP32 or BF16. Query, key and value
    may have separate row strides with consecutive columns.
    An optional out is a contiguous output buffer that shares no storage
    with the inputs or the plan.
    qk_tile sets the Tensor Core dot's feature tile in the window branch.
    peel_qk masks only the final partial feature tile when both row strides
    are multiples of eight elements. Key validity is checked in every tile.
    The auto remainder schedule streams rows at the whole-row tile limit
    of 32,768 elements when the padded degree is at least 512. Above the
    limit it keeps the existing two-pass fallback. "online" streams rows
    longer than 32 edges. "whole" uses the whole-row schedule and fallback.
    remainder_warps="auto" selects four warps on SM86 for a mixed online
    launch with both window and short-row QK tiles of 32 and two elsewhere.
    heavy_first_degree moves residual bands at or above that padded degree
    to the front of an eligible single mixed grid by default. heavy_placement
    may place those bands after the Tensor Core windows or interleave them
    at a power-of-two interval among other active CTAs. short_qk_tile sets
    the feature tile for non-streaming SIMT rows in an online launch.
    With single_launch enabled, mixed_key_tile_limit can be 32 or 64 to keep
    larger window groups in separate Tensor Core launches. All window groups
    still use the original plan.
    split_window_values tiles the Tensor Core value product above 64 features.
    Each window computes its probabilities once and reuses them for both tiles.
    """
    if (q.ndim != 2 or k.ndim != 2 or v.ndim != 2 or (q.shape[0], k.shape[0]) != plan.shape
            or q.shape[1] != k.shape[1] or not 1 <= q.shape[1] <= 128
            or v.shape[0] != k.shape[0] or not 1 <= v.shape[1] <= 128
            or not q.is_cuda
            or any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v))
            or any(not _has_pitched_rows(t) for t in (q, k, v))
            or any(t.device != q.device for t in plan._tensors())):
        raise ValueError("Expected compatible CUDA BF16 query/key/value layouts and a matching window plan")
    if type(single_launch) is not bool or (single_launch and not fuse_remainder_fill):
        raise ValueError("Single-launch hybrid attention requires selective fill")
    if mixed_key_tile_limit is not None and (
        not single_launch or type(mixed_key_tile_limit) is not int or mixed_key_tile_limit not in (32, 64)
    ):
        raise ValueError("A mixed key tile limit requires single_launch and a tile of 32 or 64")
    auto_warps = type(remainder_warps) is str and remainder_warps == "auto"
    if not auto_warps and (type(remainder_warps) is not int or remainder_warps not in (2, 4)):
        raise ValueError("Expected two, four or auto remainder warps")
    warp_count = 2 if auto_warps else remainder_warps
    if output_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected FP32 or BF16 attention output")
    if type(qk_tile) is not int or qk_tile not in (16, 32, 64):
        raise ValueError("Expected a Tensor Core QK tile of 16, 32 or 64")
    if type(peel_qk) is not bool:
        raise ValueError("Expected a boolean peel_qk option")
    if type(split_window_values) is not bool:
        raise ValueError("Expected a boolean split_window_values option")
    if type(remainder_schedule) is not str or remainder_schedule not in ("auto", "whole", "online"):
        raise ValueError("Expected an auto, whole or online remainder schedule")
    if heavy_first_degree is not None and (
        not single_launch or type(heavy_first_degree) is not int or heavy_first_degree not in (128, 256)
    ):
        raise ValueError("Heavy-first scheduling requires a single mixed grid and a degree cutoff of 128 or 256")
    if short_qk_tile is not None and (type(short_qk_tile) is not int or short_qk_tile not in (16, 32, 64)):
        raise ValueError("Expected a short-row QK tile of 16, 32 or 64")
    if (type(heavy_placement) is not str or heavy_placement not in ("front", "after-windows", "interleave")
            or (heavy_first_degree is None and heavy_placement != "front")):
        raise ValueError("Expected front, after-windows or interleave placement with a heavy-first degree")
    windows = plan.starts.numel()
    width = v.shape[1]
    shape = (q.shape[0], width)
    if out is not None:
        _validate_attention_output(out, shape, q.device, output_dtype, (q, k, v, *plan._tensors()))
    covered_rows = windows * 16
    needs_remainder = bool(plan.remaining.numel() or plan.empty_rows.numel())
    feature_tile = triton.next_power_of_2(q.shape[1])
    full_value_tile = triton.next_power_of_2(width)
    value_tile = min(64, full_value_tile)
    window_value_tile = max(16, value_tile if split_window_values else full_value_tile)
    max_tile = plan.buckets.band_tile
    whole_elements = max_tile * max(feature_tile, value_tile)
    online = ((remainder_schedule == "online" and max_tile > 32)
              or (remainder_schedule == "auto" and max_tile >= 512 and whole_elements == 32768))
    online_edges = 32 if online else 0
    short_feature_tile = feature_tile
    if online:
        short_feature_tile = min(short_qk_tile or 16, feature_tile)
        feature_tile = min(16, feature_tile)
    mixed_groups = plan.tile_groups
    mixed_windows = windows
    if mixed_key_tile_limit is not None:
        # The plan stores window groups in ascending key tile order.
        mixed_groups = tuple(group for group in plan.tile_groups if group[0] <= mixed_key_tile_limit)
        mixed_windows = sum(group[1] for group in mixed_groups)
    if single_launch and mixed_windows and (needs_remainder or len(mixed_groups) > 1):
        padded_elements = online_edges * max(feature_tile, full_value_tile) if online else whole_elements
        if padded_elements <= 32768:
            if (auto_warps and online and qk_tile == short_feature_tile == 32
                    and torch.cuda.get_device_capability(q.device) == (8, 6)):
                warp_count = 4
            limit = min(32, 32768 // (4 * max(short_feature_tile, value_tile)))
            tiles, row_ends, grid_ends, grid, heavy_count, heavy_start, placement, interleave_shift = _mixed_grid_layout(
                plan.buckets.bands, mixed_windows, limit, heavy_first_degree, heavy_placement,
            )
            empty_count = plan.empty_rows.numel()
            zero_tiles = triton.cdiv(empty_count, 16) * triton.cdiv(width, 128)
            result = torch.empty(shape, device=q.device, dtype=output_dtype) if out is None else out
            with torch.cuda.device(q.device):
                _attention_window_mixed[(mixed_windows + grid + zero_tiles,)](
                    q, k, v, plan.starts, plan.columns, plan.masks, plan.offsets, plan.remaining,
                    result, plan.buckets.row_ids, row_ends, grid_ends,
                    plan.empty_rows if zero_tiles else None, empty_count, grid,
                    mixed_windows, tiles, limit, q.shape[1], feature_tile, width, value_tile,
                    window_value_tile, mixed_groups, qk_tile, q.stride(0), k.stride(0), peel_qk,
                    online_edges, full_value_tile if online else 0, v.stride(0),
                    heavy_count, heavy_start,
                    short_feature_tile if short_feature_tile != feature_tile else None,
                    placement, interleave_shift,
                    num_warps=warp_count,
                )
                if mixed_windows != windows:
                    _launch_attention_windows(q, k, v, result, plan, plan.tile_groups[len(mixed_groups):],
                                              qk_tile, peel_qk, window_value_tile)
                _launch_long_rows(q, k, v, plan.offsets, plan.remaining, result, plan.buckets)
            return result
    if plan.remaining.numel() or (fuse_remainder_fill and plan.empty_rows.numel()):
        # Rows reserved for the Tensor Core kernel are intentionally left unwritten.
        empty_rows = plan.empty_rows if fuse_remainder_fill else None
        reserved = covered_rows if fuse_remainder_fill else 0
        result = sampled_csr_attention(
            q, k, v, plan.offsets, plan.remaining, plan.buckets,
            num_warps=warp_count, rows_per_cta=4, pack_degree=32, block_v=64,
            empty_rows=empty_rows, _reserved_rows=reserved, output_dtype=output_dtype,
            block_qk=16 if online else None, online_edges=online_edges or None,
            short_qk_tile=short_qk_tile, out=out,
        )
    elif covered_rows == q.shape[0]:
        result = torch.empty(shape, device=q.device, dtype=output_dtype) if out is None else out
    else:
        result = torch.zeros(shape, device=q.device, dtype=output_dtype) if out is None else out.zero_()
    if windows:
        with torch.cuda.device(q.device):
            _launch_attention_windows(q, k, v, result, plan, plan.tile_groups, qk_tile, peel_qk, window_value_tile)
    return result
