"""CSR row probabilities with optional fused sampled dot products."""

from ctypes import c_float
from functools import lru_cache
from typing import NamedTuple
import math

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import _has_pitched_rows, _validate, sampled_dot_csr
from torch_gpu_optimization.sparse.spmm.sparse_spmm import _store_spmm_zeros, csr_spmm


@triton.jit
def _write_row(a, b, logits, cols, out, row, first, stop, E: tl.constexpr,
               K: tl.constexpr, F: tl.constexpr, SCALE: tl.constexpr, FUSED: tl.constexpr,
               v=None, N: tl.constexpr = 0, V: tl.constexpr = 0,
               A_PITCH: tl.constexpr = None, B_PITCH: tl.constexpr = None, V_PITCH: tl.constexpr = None):
    edge = first + tl.arange(0, E)
    valid = edge < stop
    if FUSED:
        a_pitch: tl.constexpr = K if A_PITCH is None else A_PITCH
        b_pitch: tl.constexpr = K if B_PITCH is None else B_PITCH
        col = tl.load(cols + edge, valid, 0).to(tl.int64)
        score = tl.full((E,), 0, tl.float32)
        for block in tl.range(tl.cdiv(K, F), loop_unroll_factor=1):
            feature = block * F + tl.arange(0, F)
            x = tl.load(a + row * a_pitch + feature, feature < K, 0).to(tl.float32)
            y = tl.load(b + col[:, None] * b_pitch + feature[None, :],
                        valid[:, None] & (feature[None, :] < K), 0).to(tl.float32)
            score += tl.sum(x[None, :] * y, axis=1)
    else:
        score = tl.load(logits + edge, valid, 0)
    score = tl.where(valid, score * SCALE, -float("inf"))
    weights = tl.exp(score - tl.max(score, axis=0))
    probabilities = weights / tl.sum(weights, axis=0)
    if v is None:
        tl.store(out + edge, probabilities, valid)
    else:
        v_pitch: tl.constexpr = N if V_PITCH is None else V_PITCH
        for block in tl.static_range(tl.cdiv(N, V)):
            lane = block * V + tl.arange(0, V)
            values = tl.load(v + col[:, None] * v_pitch + lane[None, :],
                             valid[:, None] & (lane[None, :] < N), 0)
            result = tl.sum(probabilities[:, None] * values, axis=0)
            tl.store(out + row * N + lane, result, lane < N)


@triton.jit
def _stream_row_scores(a, b, logits, cols, edge, valid, row, E: tl.constexpr, K: tl.constexpr,
                       F: tl.constexpr, SCALE: tl.constexpr, FUSED: tl.constexpr,
                       A_PITCH: tl.constexpr, B_PITCH: tl.constexpr):
    if FUSED:
        col = tl.load(cols + edge, valid, 0).to(tl.int64)
        score = tl.full((E,), 0, tl.float32)
        for block in tl.range(tl.cdiv(K, F), loop_unroll_factor=1):
            feature = block * F + tl.arange(0, F)
            x = tl.load(a + row * A_PITCH + feature, feature < K, 0).to(tl.float32)
            y = tl.load(b + col[:, None] * B_PITCH + feature[None, :],
                        valid[:, None] & (feature[None, :] < K), 0).to(tl.float32)
            score += tl.sum(x[None, :] * y, axis=1)
    else:
        score = tl.load(logits + edge, valid, 0)
    return tl.where(valid, score * SCALE, -float("inf"))


@triton.jit
def _stream_row(a, b, logits, cols, out, row, first, stop, E: tl.constexpr, K: tl.constexpr,
                F: tl.constexpr, SCALE: tl.constexpr, FUSED: tl.constexpr,
                A_PITCH: tl.constexpr = None, B_PITCH: tl.constexpr = None):
    # A row longer than one tile is reduced in two sweeps: the first stores the
    # scaled scores and accumulates the maximum and mass, the second normalizes.
    a_pitch: tl.constexpr = K if A_PITCH is None else A_PITCH
    b_pitch: tl.constexpr = K if B_PITCH is None else B_PITCH
    lanes = tl.arange(0, E)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0, tl.float32)
    for begin in tl.range(first, stop, E, loop_unroll_factor=1):
        edge = begin + lanes
        valid = edge < stop
        score = _stream_row_scores(a, b, logits, cols, edge, valid, row, E, K, F, SCALE, FUSED,
                                   a_pitch, b_pitch)
        tl.store(out + edge, score, valid)
        next_maximum = tl.maximum(maximum, tl.max(score, axis=0))
        denominator = denominator * tl.exp(maximum - next_maximum) + tl.sum(tl.exp(score - next_maximum), axis=0)
        maximum = next_maximum
    for begin in tl.range(first, stop, E, loop_unroll_factor=1):
        edge = begin + lanes
        valid = edge < stop
        score = tl.load(out + edge, valid, -float("inf"))
        tl.store(out + edge, tl.exp(score - maximum) / denominator, valid)


@triton.jit
def _row_probabilities(a, b, logits, offsets, cols, out, E: tl.constexpr, K: tl.constexpr,
                       F: tl.constexpr, SCALE: tl.constexpr, FUSED: tl.constexpr, row_ids=None, row_begin=0,
                       A_PITCH: tl.constexpr = None, B_PITCH: tl.constexpr = None, STREAM: tl.constexpr = False):
    row = tl.program_id(0).to(tl.int64)
    if row_ids is not None:
        row = tl.load(row_ids + row_begin + row).to(tl.int64)
    first = tl.load(offsets + row).to(tl.int64)
    stop = tl.load(offsets + row + 1).to(tl.int64)
    if first < stop:
        if STREAM:
            if stop - first > E:
                _stream_row(a, b, logits, cols, out, row, first, stop, E, K, F, SCALE, FUSED,
                            A_PITCH=A_PITCH, B_PITCH=B_PITCH)
            else:
                _write_row(a, b, logits, cols, out, row, first, stop, E, K, F, SCALE, FUSED,
                           A_PITCH=A_PITCH, B_PITCH=B_PITCH)
        else:
            _write_row(a, b, logits, cols, out, row, first, stop, E, K, F, SCALE, FUSED,
                       A_PITCH=A_PITCH, B_PITCH=B_PITCH)


@triton.jit
def _dispatch_bands(a, b, offsets, cols, out, row_ids, ends, TILES: tl.constexpr,
                    K: tl.constexpr, F: tl.constexpr, SCALE: tl.constexpr,
                    v=None, N: tl.constexpr = 0, V: tl.constexpr = 0,
                    empty_rows=None, active_count=0, empty_count=0, row_begin=0,
                    A_PITCH: tl.constexpr = None, B_PITCH: tl.constexpr = None, V_PITCH: tl.constexpr = None):
    pid = tl.program_id(0)
    if empty_rows is not None:
        if pid >= active_count:
            _store_spmm_zeros(pid - active_count, out, empty_rows, empty_count, N, 16, 128)
        else:
            _dispatch_active(a, b, offsets, cols, out, row_ids, ends, TILES, K, F, SCALE, v, N, V,
                             row_begin, A_PITCH, B_PITCH, V_PITCH)
    else:
        _dispatch_active(a, b, offsets, cols, out, row_ids, ends, TILES, K, F, SCALE, v, N, V,
                         row_begin, A_PITCH, B_PITCH, V_PITCH)


@triton.jit
def _dispatch_active(a, b, offsets, cols, out, row_ids, ends, TILES: tl.constexpr,
                     K: tl.constexpr, F: tl.constexpr, SCALE: tl.constexpr, v,
                     N: tl.constexpr, V: tl.constexpr, row_begin, A_PITCH: tl.constexpr, B_PITCH: tl.constexpr, V_PITCH: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(row_ids + row_begin + pid).to(tl.int64)
    first = tl.load(offsets + row).to(tl.int64)
    stop = tl.load(offsets + row + 1).to(tl.int64)
    begin = 0
    for band in tl.static_range(len(TILES)):
        end = ends[band]
        if (pid >= begin) & (pid < end):
            _write_row(a, b, None, cols, out, row, first, stop, TILES[band], K, F, SCALE, True,
                       v, N, V, A_PITCH, B_PITCH, V_PITCH)
        begin = end


@triton.jit
def _write_packed_rows(a, b, v, offsets, cols, out, row_ids, index, stop_index,
                       R: tl.constexpr, E: tl.constexpr, K: tl.constexpr, F: tl.constexpr,
                       N: tl.constexpr, V: tl.constexpr, SCALE: tl.constexpr,
                       A_PITCH: tl.constexpr, B_PITCH: tl.constexpr, V_PITCH: tl.constexpr):
    ids = index + tl.arange(0, R)
    present = ids < stop_index
    row = tl.load(row_ids + ids, present, 0).to(tl.int64)
    start = tl.load(offsets + row, present, 0).to(tl.int64)
    stop = tl.load(offsets + row + 1, present, 0).to(tl.int64)
    edge = start[:, None] + tl.arange(0, E)[None, :]
    valid = edge < stop[:, None]
    col = tl.load(cols + edge, valid, 0).to(tl.int64)
    score = tl.full((R, E), 0, tl.float32)
    for block in tl.range(tl.cdiv(K, F), loop_unroll_factor=1):
        feature = block * F + tl.arange(0, F)
        q = tl.load(a + row[:, None] * A_PITCH + feature[None, :],
                    present[:, None] & (feature[None, :] < K), 0).to(tl.float32)
        k = tl.load(b + col[:, :, None] * B_PITCH + feature[None, None, :],
                    valid[:, :, None] & (feature[None, None, :] < K), 0).to(tl.float32)
        score += tl.sum(q[:, None, :] * k, axis=2)
    score *= SCALE
    score = tl.where(valid, score, -float("inf"))
    maximum = tl.where(present, tl.max(score, axis=1), 0.0)
    weights = tl.exp(score - maximum[:, None])
    denom = tl.where(present, tl.sum(weights, axis=1), 1.0)
    probabilities = weights / denom[:, None]
    for block in tl.static_range(tl.cdiv(N, V)):
        lane = block * V + tl.arange(0, V)
        values = tl.load(v + col[:, :, None] * V_PITCH + lane[None, None, :],
                         valid[:, :, None] & (lane[None, None, :] < N), 0)
        result = tl.sum(probabilities[:, :, None] * values, axis=1)
        tl.store(out + row[:, None] * N + lane[None, :], result,
                 present[:, None] & (lane[None, :] < N))


@triton.jit
def _write_online_row(a, b, v, cols, out, row, start, stop,
                      E: tl.constexpr, K: tl.constexpr, F: tl.constexpr,
                      N: tl.constexpr, V: tl.constexpr, SCALE: tl.constexpr,
                      A_PITCH: tl.constexpr, B_PITCH: tl.constexpr, V_PITCH: tl.constexpr):
    offsets = tl.arange(0, E)
    lanes = tl.arange(0, V)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0, tl.float32)
    result = tl.full((V,), 0, tl.float32)
    for first in tl.range(start, stop, E, loop_unroll_factor=1):
        edge = first + offsets
        valid = edge < stop
        col = tl.load(cols + edge, valid, 0).to(tl.int64)
        score = tl.full((E,), 0, tl.float32)
        for block in tl.range(tl.cdiv(K, F), loop_unroll_factor=1):
            feature = block * F + tl.arange(0, F)
            query = tl.load(a + row * A_PITCH + feature, feature < K, 0).to(tl.float32)
            keys = tl.load(b + col[:, None] * B_PITCH + feature[None, :],
                           valid[:, None] & (feature[None, :] < K), 0).to(tl.float32)
            score += tl.sum(query[None, :] * keys, axis=1)
        score = tl.where(valid, score * SCALE, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(score, axis=0))
        correction = tl.exp(maximum - next_maximum)
        weights = tl.exp(score - next_maximum)
        values = tl.load(v + col[:, None] * V_PITCH + lanes[None, :],
                         valid[:, None] & (lanes[None, :] < N), 0)
        previous_weight = correction * denominator
        denominator = previous_weight + tl.sum(weights, axis=0)
        # Normalize each contribution before multiplying by V to avoid
        # overflowing on finite V whose row average is representable.
        probabilities = weights / denominator
        result = (previous_weight / denominator) * result + tl.sum(probabilities[:, None] * values, axis=0)
        maximum = next_maximum
    tl.store(out + row * N + lanes, result, lanes < N)


@triton.jit
def _write_attention_partial(a, b, v, cols, work, row, first, stop, slot,
                             E: tl.constexpr, K: tl.constexpr, F: tl.constexpr,
                             N: tl.constexpr, V: tl.constexpr, SCALE: tl.constexpr,
                             WORK_STRIDE: tl.constexpr, STATS_OFFSET: tl.constexpr,
                             A_PITCH: tl.constexpr, B_PITCH: tl.constexpr, V_PITCH: tl.constexpr):
    edges = first + tl.arange(0, E)
    valid = edges < stop
    col = tl.load(cols + edges, valid, 0).to(tl.int64)
    score = tl.full((E,), 0, tl.float32)
    for block in tl.range(tl.cdiv(K, F), loop_unroll_factor=1):
        feature = block * F + tl.arange(0, F)
        query = tl.load(a + row * A_PITCH + feature, feature < K, 0).to(tl.float32)
        keys = tl.load(b + col[:, None] * B_PITCH + feature[None, :],
                       valid[:, None] & (feature[None, :] < K), 0).to(tl.float32)
        score += tl.sum(query[None, :] * keys, axis=1)
    score = tl.where(valid, score * SCALE, -float("inf"))
    maximum = tl.max(score, axis=0)
    # Padded slots have no mass and write zero for every channel.
    weights = tl.exp(score - tl.where(first < stop, maximum, 0.0))
    mass = tl.sum(weights, axis=0)
    channels = tl.arange(0, V)
    values = tl.load(v + col[:, None] * V_PITCH + channels[None, :],
                     valid[:, None] & (channels[None, :] < N), 0)
    result = tl.sum((weights / tl.where(mass > 0, mass, 1.0))[:, None] * values, axis=0)
    slot = slot.to(tl.int64)
    if WORK_STRIDE:
        value_base = work + slot * WORK_STRIDE
        stats = work + STATS_OFFSET + slot * 2
    else:
        stats = work + slot * (N + 2)
        value_base = stats + 2
    tl.store(stats, maximum)
    tl.store(stats + 1, mass)
    tl.store(value_base + channels, result, channels < N)


@triton.jit
def _merge_attention_partials(work, row_ids, out, row_ends, grid_ends, first_row, first_slot,
                              PARTS: tl.constexpr, N: tl.constexpr, V: tl.constexpr,
                              WORK_STRIDE: tl.constexpr, STATS_OFFSET: tl.constexpr, row_slots=None):
    pid = tl.program_id(0) + first_row
    begin = first_row
    slot_begin = first_slot
    for band in tl.static_range(len(PARTS)):
        end = row_ends[band]
        if (pid >= begin) & (pid < end):
            lane = tl.arange(0, PARTS[band])
            if row_slots is None:
                slots = slot_begin - first_slot + (pid - begin).to(tl.int64) * PARTS[band]
                valid = lane < PARTS[band]
            else:
                index = pid - first_row
                slots = tl.load(row_slots + index).to(tl.int64)
                valid = slots + lane < tl.load(row_slots + index + 1)
            if WORK_STRIDE:
                value_base = work + (slots + lane) * WORK_STRIDE
                stats = work + STATS_OFFSET + (slots + lane) * 2
            else:
                stats = work + (slots + lane) * (N + 2)
                value_base = stats + 2
            maximum = tl.load(stats, valid, -float("inf"))
            mass = tl.load(stats + 1, valid, 0)
            weights = tl.exp(maximum - tl.max(maximum, axis=0)) * mass
            probability = weights / tl.sum(weights, axis=0)
            channels = tl.arange(0, V)
            values = tl.load(value_base[:, None] + channels[None, :],
                             valid[:, None] & (channels[None, :] < N), 0)
            result = tl.sum(probability[:, None] * values, axis=0)
            row = tl.load(row_ids + pid).to(tl.int64)
            tl.store(out + row * N + channels, result, channels < N)
        begin = end
        slot_begin = grid_ends[band]


@triton.jit
def _packed_attention(a, b, v, offsets, cols, out, row_ids, row_ends, grid_ends,
                      TILES: tl.constexpr, R: tl.constexpr, LIMIT: tl.constexpr, K: tl.constexpr, F: tl.constexpr,
                      N: tl.constexpr, V: tl.constexpr, SCALE: tl.constexpr,
                      empty_rows, empty_count, active_grid,
                      ONLINE: tl.constexpr = 0, FULL_V: tl.constexpr = 0, work=None, first_slot=0, SPLIT_ABOVE: tl.constexpr = 0, slot_rows=None, row_slots=None, split_row_start=0,
                      WORK_STRIDE: tl.constexpr = 0, STATS_OFFSET: tl.constexpr = 0, PID_OFFSET: tl.constexpr = 0,
                      A_PITCH: tl.constexpr = None, B_PITCH: tl.constexpr = None, V_PITCH: tl.constexpr = None, program=None, SHORT_F: tl.constexpr = None):
    a_pitch: tl.constexpr = K if A_PITCH is None else A_PITCH
    b_pitch: tl.constexpr = K if B_PITCH is None else B_PITCH
    v_pitch: tl.constexpr = N if V_PITCH is None else V_PITCH
    short_f: tl.constexpr = F if SHORT_F is None else SHORT_F
    pid = (tl.program_id(0) if program is None else program) - PID_OFFSET
    grid_begin = 0
    row_begin = 0
    for band in tl.static_range(len(TILES)):
        grid_end = grid_ends[band]
        row_end = row_ends[band]
        if (pid >= grid_begin) & (pid < grid_end):
            if TILES[band] <= LIMIT:
                index = row_begin + (pid - grid_begin).to(tl.int64) * R
                _write_packed_rows(a, b, v, offsets, cols, out, row_ids, index, row_end,
                                   R, TILES[band], K, short_f, N, V, SCALE, a_pitch, b_pitch, v_pitch)
            else:
                local = pid - grid_begin
                if work is not None and TILES[band] > SPLIT_ABOVE:
                    parts: tl.constexpr = TILES[band] // ONLINE
                    if slot_rows is None:
                        index = row_begin + local // parts
                        tile_index = local % parts
                    else:
                        slot = pid - first_slot
                        index = tl.load(slot_rows + slot)
                        tile_index = slot - tl.load(row_slots + index - split_row_start)
                else:
                    index = row_begin + local
                row = tl.load(row_ids + index).to(tl.int64)
                start = tl.load(offsets + row).to(tl.int64)
                stop = tl.load(offsets + row + 1).to(tl.int64)
                if ONLINE and TILES[band] > ONLINE:
                    if work is not None and TILES[band] > SPLIT_ABOVE:
                        _write_attention_partial(
                            a, b, v, cols, work, row, start + tile_index * ONLINE,
                            stop, pid - first_slot, ONLINE, K, F, N, FULL_V, SCALE, WORK_STRIDE, STATS_OFFSET,
                            a_pitch, b_pitch, v_pitch,
                        )
                    else:
                        _write_online_row(a, b, v, cols, out, row, start, stop,
                                          ONLINE, K, F, N, FULL_V, SCALE, a_pitch, b_pitch, v_pitch)
                else:
                    _write_row(a, b, None, cols, out, row, start, stop, TILES[band],
                               K, short_f, SCALE, True, v, N, V, a_pitch, b_pitch, v_pitch)
        grid_begin = grid_end
        row_begin = row_end
    if empty_rows is not None:
        if pid >= active_grid:
            _store_spmm_zeros(pid - active_grid, out, empty_rows, empty_count, N, 16, 128)


@triton.jit
def _long_attention_partials(a, b, v, offsets, cols, work, stats, row_ids, long_slots, row_begin, long_count,
                             CHUNK: tl.constexpr, E: tl.constexpr, K: tl.constexpr, F: tl.constexpr,
                             N: tl.constexpr, V: tl.constexpr, SCALE: tl.constexpr, WORK_STRIDE: tl.constexpr,
                             A_PITCH: tl.constexpr, B_PITCH: tl.constexpr, V_PITCH: tl.constexpr):
    """Reduce one chunk of a row above the band limit to a maximum, a mass and a normalized value."""
    slot = tl.program_id(0).to(tl.int64)
    index = tl.load(long_slots + long_count + 1 + slot).to(tl.int64)
    row = tl.load(row_ids + row_begin + index).to(tl.int64)
    start = tl.load(offsets + row).to(tl.int64) + (slot - tl.load(long_slots + index)) * CHUNK
    stop = tl.minimum(start + CHUNK, tl.load(offsets + row + 1).to(tl.int64))
    lanes = tl.arange(0, E)
    channels = tl.arange(0, V)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0, tl.float32)
    result = tl.full((V,), 0, tl.float32)
    for first in tl.range(start, stop, E, loop_unroll_factor=1):
        edge = first + lanes
        valid = edge < stop
        col = tl.load(cols + edge, valid, 0).to(tl.int64)
        score = tl.full((E,), 0, tl.float32)
        for block in tl.range(tl.cdiv(K, F), loop_unroll_factor=1):
            feature = block * F + tl.arange(0, F)
            query = tl.load(a + row * A_PITCH + feature, feature < K, 0).to(tl.float32)
            keys = tl.load(b + col[:, None] * B_PITCH + feature[None, :],
                           valid[:, None] & (feature[None, :] < K), 0).to(tl.float32)
            score += tl.sum(query[None, :] * keys, axis=1)
        score = tl.where(valid, score * SCALE, -float("inf"))
        next_maximum = tl.maximum(maximum, tl.max(score, axis=0))
        weights = tl.exp(score - next_maximum)
        values = tl.load(v + col[:, None] * V_PITCH + channels[None, :],
                         valid[:, None] & (channels[None, :] < N), 0)
        previous = tl.exp(maximum - next_maximum) * denominator
        denominator = previous + tl.sum(weights, axis=0)
        result = (previous / denominator) * result + tl.sum((weights / denominator)[:, None] * values, axis=0)
        maximum = next_maximum
    tl.store(stats + slot * 2, maximum)
    tl.store(stats + slot * 2 + 1, denominator)
    tl.store(work + slot * WORK_STRIDE + channels, result, channels < N)


@triton.jit
def _merge_long_attention(work, stats, row_ids, long_slots, out, row_begin,
                          P: tl.constexpr, N: tl.constexpr, V: tl.constexpr, WORK_STRIDE: tl.constexpr):
    """Combine every chunk of one long row with a streaming softmax over the chunk statistics."""
    index = tl.program_id(0).to(tl.int64)
    begin = tl.load(long_slots + index).to(tl.int64)
    end = tl.load(long_slots + index + 1).to(tl.int64)
    lanes = tl.arange(0, P)
    channels = tl.arange(0, V)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0, tl.float32)
    result = tl.full((V,), 0, tl.float32)
    for first in tl.range(begin, end, P, loop_unroll_factor=1):
        part = first + lanes
        valid = part < end
        part_maximum = tl.load(stats + part * 2, valid, -float("inf"))
        mass = tl.load(stats + part * 2 + 1, valid, 0)
        next_maximum = tl.maximum(maximum, tl.max(part_maximum, axis=0))
        weights = tl.exp(part_maximum - next_maximum) * mass
        values = tl.load(work + part[:, None] * WORK_STRIDE + channels[None, :],
                         valid[:, None] & (channels[None, :] < N), 0)
        previous = tl.exp(maximum - next_maximum) * denominator
        denominator = previous + tl.sum(weights, axis=0)
        result = (previous / denominator) * result + tl.sum((weights / denominator)[:, None] * values, axis=0)
        maximum = next_maximum
    row = tl.load(row_ids + row_begin + index).to(tl.int64)
    tl.store(out + row * N + channels, result, channels < N)


LONG_ROW_DEGREE = 1024  # Rows above this degree are chunked instead of banded.


def _row_tile(max_degree, nnz):
    if (type(max_degree) is not int or max_degree < 0
            or (nnz and not max_degree)):
        raise ValueError("Expected a valid static maximum CSR row degree")
    return triton.next_power_of_2(max(1, min(max_degree, LONG_ROW_DEGREE)))


def _launch_row_softmax(logits, offsets, tile, scale, out, stream=False):
    if logits.numel():
        with torch.cuda.device(logits.device):
            _row_probabilities[(offsets.numel() - 1,)](
                None, None, logits, offsets, None, out, tile, 1, 1, scale, False, STREAM=stream,
            )
    return out


def csr_row_softmax(logits, offsets, max_degree, *, scale=1.0):
    """Return FP32 probabilities using valid CSR offsets and a static degree bound.

    Offsets must start at zero and end at logits.numel(). The supplied bound
    must be at least as large as the degree of every row. With a bound above
    1,024, rows longer than 1,024 entries are reduced in two streaming sweeps.
    """
    if (logits.ndim != 1 or not logits.is_cuda or logits.dtype != torch.float32 or not logits.is_contiguous()
            or offsets.ndim != 1 or not offsets.numel() or offsets.device != logits.device
            or offsets.dtype != torch.int32 or not offsets.is_contiguous()):
        raise ValueError("Expected CUDA FP32 logits and contiguous CSR offsets")
    scale = c_float(scale).value
    if not math.isfinite(scale):
        raise ValueError("Expected a finite FP32 softmax scale")
    tile = _row_tile(max_degree, logits.numel())
    return _launch_row_softmax(logits, offsets, tile, scale, torch.empty_like(logits),
                               stream=max_degree > LONG_ROW_DEGREE)


def sampled_csr_softmax(a, b, offsets, cols, max_degree):
    """Return scaled sampled-dot softmax in original CSR edge order.

    Offsets and columns must form a valid CSR mask, and max_degree must
    bound every row. Tiles above 32768 padded elements fall back to two passes.
    Rows longer than 1,024 entries are streamed when max_degree allows them.
    """
    _validate(a, b, offsets, cols, low_precision=True, allow_pitched=True)
    if offsets.numel() != a.shape[0] + 1:
        raise ValueError("Expected one CSR offset per query plus a terminal offset")
    tile = _row_tile(max_degree, cols.numel())
    features = triton.next_power_of_2(a.shape[1])
    scale = a.shape[1]**-0.5
    if tile * features > 32768:
        logits = sampled_dot_csr(a, b, offsets, cols)
        # Each CTA reads and reduces its entire CSR row before replacing it.
        return _launch_row_softmax(logits, offsets, tile, c_float(scale).value, logits,
                                   stream=max_degree > LONG_ROW_DEGREE)
    out = torch.empty(cols.shape, dtype=torch.float32, device=a.device)
    if cols.numel():
        with torch.cuda.device(a.device):
            _row_probabilities[(a.shape[0],)](
                a, b, None, offsets, cols, out, tile, a.shape[1], features,
                scale, True, A_PITCH=a.stride(0), B_PITCH=b.stride(0), num_warps=4,
                STREAM=max_degree > LONG_ROW_DEGREE,
            )
    return out


class RowBuckets(NamedTuple):
    """Active rows grouped by padded degree.

    row_ids lists the rows of each band in turn and then the long_count rows
    whose degree exceeds 1,024. long_slots holds the first chunk slot of each
    long row plus a terminal count, followed by the long-row index of every
    slot. A slot covers long_chunk consecutive entries of its row.
    empty_rows optionally lists the rows without entries in ascending order.
    """

    row_count: int
    nnz: int
    max_degree: int
    row_ids: torch.Tensor
    bands: tuple
    long_count: int = 0
    long_chunk: int = 0
    long_slots: torch.Tensor | None = None
    empty_rows: torch.Tensor | None = None

    def to(self, device):
        slots = self.long_slots.to(device) if self.long_slots is not None else None
        empty = self.empty_rows.to(device) if self.empty_rows is not None else None
        return self._replace(row_ids=self.row_ids.to(device), long_slots=slots, empty_rows=empty)

    @property
    def banded_count(self):
        return self.row_ids.numel() - self.long_count

    @property
    def band_tile(self):
        return self.bands[-1][0] if self.bands else 1


BAND_TILES = (4, 8, 16, 32, 64, 128, 256, 512, 1024)


def make_row_buckets(offsets, *, long_chunk=256, list_empty_rows=True):
    """Prepare degree buckets from CSR offsets for a fixed mask.

    The plan is built with tensor operations on the device of offsets, so CUDA
    offsets give a CUDA plan without a host round trip of the row lists. Rows
    above 1,024 entries are cut into chunks of long_chunk entries.
    list_empty_rows keeps the IDs of rows without entries in the plan, which
    lets sampled_csr_attention_banded zero only those rows.
    """
    if (offsets.ndim != 1 or not offsets.numel()
            or offsets.dtype != torch.int32 or offsets.numel() - 1 > torch.iinfo(torch.int32).max
            or offsets[0].item() != 0 or (offsets[1:] < offsets[:-1]).any().item()):
        raise ValueError("Expected nondecreasing int32 CSR offsets starting at zero")
    if type(long_chunk) is not int or long_chunk not in (128, 256, 512, 1024, 2048, 4096):
        raise ValueError("Expected a long-row chunk of 128 to 4096 entries")
    degrees = offsets.diff()
    max_degree = degrees.max().item() if degrees.numel() else 0
    nnz = offsets[-1].item()
    _row_tile(max_degree, nnz)
    device = offsets.device
    # Band b holds degrees in (BAND_TILES[b - 1], BAND_TILES[b]]; index 9 is the long tail.
    edges = torch.tensor(BAND_TILES, dtype=torch.int32, device=device)
    band = torch.bucketize(degrees, edges)
    band[degrees == 0] = len(BAND_TILES) + 1
    counts = torch.bincount(band, minlength=len(BAND_TILES) + 2).tolist()
    # One pass per occupied band keeps ascending row order and is cheaper than a stable sort.
    groups = [torch.nonzero(band == index, as_tuple=True)[0] for index in range(len(BAND_TILES) + 1) if counts[index]]
    ids = torch.cat(groups).int() if groups else torch.empty(0, dtype=torch.int32, device=device)
    bands, begin = [], 0
    maximum_tile = triton.next_power_of_2(max(1, min(max_degree, LONG_ROW_DEGREE)))
    for tile, count in zip(BAND_TILES, counts):
        if count:
            # The last occupied band keeps the tile of the largest banded degree.
            bands.append((min(tile, maximum_tile), begin, count))
            begin += count
    long_count = counts[len(BAND_TILES)]
    chunks = (degrees[ids[begin:].long()] + (long_chunk - 1)) // long_chunk
    first = torch.cat((chunks.new_zeros(1), chunks.cumsum(0, dtype=torch.int32)))
    owners = torch.arange(long_count, dtype=torch.int32, device=device).repeat_interleave(chunks)
    empty = torch.nonzero(band == len(BAND_TILES) + 1, as_tuple=True)[0].int() if list_empty_rows else None
    return RowBuckets(degrees.numel(), nnz, max_degree, ids, tuple(bands),
                      long_count, long_chunk if long_count else 0, torch.cat((first, owners)), empty)


class AttentionEdgeSlots(NamedTuple):
    edge_tile: int
    cutoff: int
    band_slots: tuple
    slot_rows: torch.Tensor
    row_slots: torch.Tensor

    def to(self, device):
        return self._replace(slot_rows=self.slot_rows.to(device), row_slots=self.row_slots.to(device))


def make_attention_edge_slots(offsets, plan, edge_tile, cutoff):
    """Prepare exact edge slots from the same CPU offsets as the bucket plan."""
    if (offsets.device.type != "cpu" or plan.row_ids.device.type != "cpu"
            or offsets.shape != (plan.row_count + 1,) or offsets.dtype != torch.int32
            or type(edge_tile) is not int or edge_tile not in (32, 64, 128)
            or type(cutoff) is not int or cutoff not in (32, 64, 128, 256, 512)):
        raise ValueError("Expected matching CPU CSR offsets, row plan and edge parameters")
    cutoff = max(edge_tile, cutoff)
    selected = tuple(band for band in plan.bands if band[0] > cutoff)
    first = selected[0][1] if selected else plan.banded_count
    rows = plan.row_ids[first:plan.banded_count]
    degrees = offsets.diff()[rows]
    counts = (degrees + edge_tile - 1) // edge_tile
    row_slots = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    band_slots = tuple((row_slots[begin + count - first] - row_slots[begin - first]).item()
                       for _, begin, count in selected)
    slot_rows = torch.arange(first, plan.banded_count, dtype=torch.int32).repeat_interleave(counts)
    return AttentionEdgeSlots(edge_tile, cutoff, band_slots, slot_rows, row_slots)


def _validate_row_buckets(a, offsets, cols, plan):
    if (plan.row_count != a.shape[0] or offsets.numel() != plan.row_count + 1 or cols.numel() != plan.nnz
            or plan.row_ids.ndim != 1 or plan.row_ids.device != a.device
            or plan.row_ids.dtype != torch.int32 or not plan.row_ids.is_contiguous()):
        raise ValueError("Expected a matching CUDA row bucket plan")
    slots = plan.long_slots
    if plan.long_count and (
        slots is None or slots.ndim != 1 or slots.device != a.device or slots.dtype != torch.int32
        or not slots.is_contiguous() or slots.numel() <= plan.long_count
        or not 0 < plan.long_count <= plan.row_ids.numel() or plan.long_chunk < 1
    ):
        raise ValueError("Expected matching CUDA chunk slots for the long rows of the plan")


def _launch_long_rows(a, b, values, offsets, cols, out, plan, *, edge_tile=None, feature_tile=None,
                      num_warps=2, merge_warps=4):
    """Write the rows above 1,024 entries: one CTA per chunk, then one merge CTA per row."""
    if not plan.long_count:
        return
    width = values.shape[1]
    value_tile = triton.next_power_of_2(width)
    # Measured on a 4090 with 64 and 128 features: 64 entries, a QK tile of up to 64 and two warps.
    features = min(feature_tile or 64, triton.next_power_of_2(a.shape[1]))
    edges = edge_tile or (64 if 64 * max(features, value_tile) <= 32768 else 32)
    slot_count = plan.long_slots.numel() - plan.long_count - 1
    # Vectors start on 16-float boundaries; the two statistics per slot follow them.
    stride = triton.cdiv(width, 16) * 16
    work = out.new_empty(slot_count * (stride + 2), dtype=torch.float32)
    stats = work[slot_count * stride:]
    banded = plan.banded_count
    _long_attention_partials[(slot_count,)](
        a, b, values, offsets, cols, work, stats, plan.row_ids, plan.long_slots, banded, plan.long_count,
        plan.long_chunk, edges, a.shape[1], features, width, value_tile, a.shape[1]**-0.5, stride,
        a.stride(0), b.stride(0), values.stride(0), num_warps=num_warps,
    )
    _merge_long_attention[(plan.long_count,)](
        work, stats, plan.row_ids, plan.long_slots, out, banded,
        max(1, min(16, 16384 // value_tile)), width, value_tile, stride, num_warps=merge_warps,
    )


def sampled_csr_softmax_bucketed(a, b, offsets, cols, plan, *, one_tile=False, single_launch=False):
    """Use active rows from an unchanged plan built for the supplied offsets.

    By default each occupied degree band gets its own launch. one_tile uses
    one launch for all active rows, with the highest band capacity.
    single_launch dispatches the occupied bands in one launch.
    """
    if one_tile and single_launch:
        raise ValueError("Choose one_tile or single_launch")
    _validate(a, b, offsets, cols, low_precision=True, allow_pitched=True)
    _validate_row_buckets(a, offsets, cols, plan)
    tile = plan.band_tile
    features = triton.next_power_of_2(a.shape[1])
    if tile * features > 32768:
        return sampled_csr_softmax(a, b, offsets, cols, plan.max_degree)
    result = torch.empty(cols.shape, device=a.device, dtype=torch.float32)
    if not plan.nnz:
        return result
    scale = a.shape[1]**-0.5
    with torch.cuda.device(a.device):
        if single_launch and len(plan.bands) > 1:
            tiles = tuple(size for size, _, _ in plan.bands)
            ends = tuple(begin + count for _, begin, count in plan.bands)
            _dispatch_bands[(plan.banded_count,)](
                a, b, offsets, cols, result, plan.row_ids, ends, tiles, a.shape[1], features, scale,
                A_PITCH=a.stride(0), B_PITCH=b.stride(0), num_warps=4,
            )
        else:
            bands = ((tile, 0, plan.banded_count),) if one_tile else plan.bands
            for bucket_tile, begin, count in bands:
                _row_probabilities[(count,)](
                    a, b, None, offsets, cols, result, bucket_tile, a.shape[1], features,
                    scale, True, row_ids=plan.row_ids, row_begin=begin,
                    A_PITCH=a.stride(0), B_PITCH=b.stride(0), num_warps=4,
                )
        if plan.long_count:
            # Long rows stream through the largest tile that keeps E * F within one CTA.
            _row_probabilities[(plan.long_count,)](
                a, b, None, offsets, cols, result, min(LONG_ROW_DEGREE, 32768 // features), a.shape[1], features,
                scale, True, row_ids=plan.row_ids, row_begin=plan.banded_count,
                A_PITCH=a.stride(0), B_PITCH=b.stride(0), num_warps=4, STREAM=True,
            )
    return result


def _validate_attention_output(out, shape, device, dtype, tensors):
    if (not isinstance(out, torch.Tensor) or out.layout != torch.strided
            or out.shape != shape or out.device != device or out.dtype != dtype
            or not out.is_contiguous() or out.is_neg() or out.requires_grad
            or any(tensor is not None and _storage_alias(out, tensor) for tensor in tensors)):
        raise ValueError("Expected a non-aliasing contiguous attention output matching the requested device, shape and dtype")


@lru_cache(maxsize=128)
def _packed_grid_layout(bands, rows_per_cta, pack_limit, split_tile, split_cutoff, band_slots):
    tiles, row_ends, grid_ends = [], [], []
    parts, merge_rows, merge_grid = [], [], []
    grid = first_row = first_slot = 0
    for tile, begin, count in bands:
        if split_tile and tile > split_cutoff:
            if not parts:
                first_row, first_slot = begin, grid
            part_count = tile // split_tile
            grid += part_count * count if band_slots is None else band_slots[len(parts)]
            parts.append(part_count)
            merge_rows.append(begin + count)
            merge_grid.append(grid)
        else:
            packed = rows_per_cta if tile <= pack_limit else 1
            grid += triton.cdiv(count, packed)
        tiles.append(tile)
        row_ends.append(begin + count)
        grid_ends.append(grid)
    return (grid, tuple(tiles), tuple(row_ends), tuple(grid_ends),
            first_row, first_slot, tuple(parts), tuple(merge_rows), tuple(merge_grid))


def sampled_csr_attention(a, b, values, offsets, cols, plan, *, empty_rows=None, num_warps=4, block_v=None, split_degree=None,
                          rows_per_cta=1, pack_degree=16, block_qk=None, online_edges=None, parallel_edges=False,
                          split_above=None, edge_slots=None, output_dtype=torch.float32, aligned_workspace=False, merge_warps=4,
                          _reserved_rows=0, short_qk_tile=None, out=None):
    """Return softmax(QK) @ V for the fixed CSR mask in plan.

    Query, key and value features can use independent row strides with
    consecutive columns and no overlap between rows. Empty rows produce
    zeros. Values use the same key ordering as b. Optional CUDA int32 empty_rows must enumerate
    each empty row exactly once for the same fixed mask. This fuses zero fill
    into the attention launch. block_v optionally limits the number of value
    columns reduced at once while reusing the row probabilities. Requests
    requiring more than eight chunks use the default full-width tile.
    With split_degree, degree bands above the threshold use a separate
    four-warp launch. Other bands use num_warps. Empty rows are filled once.
    rows_per_cta optionally packs up to four rows per CTA in degree bands
    whose capacity is at most pack_degree. Packing uses a single launch and
    cannot be combined with split_degree. Large packed tiles retain one row
    per CTA. block_qk optionally bounds the feature tile. The kernel
    accumulates feature chunks in FP32 before normalizing each row.
    online_edges optionally streams rows in larger degree bands with an
    online softmax and a full-width value accumulator. It shares a launch
    with ordinary short rows and cannot be combined with split_degree.
    short_qk_tile optionally sets the feature tile for those short rows.
    parallel_edges optionally computes long-row tiles in independent CTAs
    and merges their normalized outputs in a second launch. split_above
    restricts parallel splitting to degree bands above that cutoff.
    edge_slots optionally supplies exact slots prepared for the same mask,
    row plan, edge size and cutoff.
    merge_warps controls the final reduction of parallel edge tiles.
    aligned_workspace stores split value vectors with 16-float alignment
    and places their FP32 softmax statistics after the vectors.
    V may be FP32 or BF16. Weighted sums accumulate in FP32 and store in
    output_dtype, which can be FP32 or BF16. A supplied out must be contiguous
    and must not share storage with the inputs or plan.
    Rows above 1,024 entries are not banded. Each is cut into the chunks of
    the plan, every chunk is reduced by its own CTA with an online softmax,
    and one CTA per row merges the chunk results. These two launches follow
    the launch for the banded rows and leave its schedule unchanged.
    This is a forward-only operator.
    """
    _validate(a, b, offsets, cols, low_precision=True, allow_pitched=True)
    _validate_row_buckets(a, offsets, cols, plan)
    if (values.ndim != 2 or values.shape[0] != b.shape[0]
            or values.dtype not in (torch.float32, torch.bfloat16) or values.device != a.device
            or not _has_pitched_rows(values)):
        raise ValueError("Expected row-major FP32 or BF16 values on the feature device")
    active_count = plan.row_ids.numel()
    if (type(_reserved_rows) is not int or not 0 <= _reserved_rows <= a.shape[0] - active_count
            or (_reserved_rows and empty_rows is None)):
        raise ValueError("Reserved attention rows require an explicit empty row plan")
    if empty_rows is not None and (
        empty_rows.shape != (a.shape[0] - active_count - _reserved_rows,)
        or empty_rows.device != a.device or empty_rows.dtype != torch.int32
        or not empty_rows.is_contiguous()
    ):
        raise ValueError("Expected matching contiguous CUDA int32 empty row IDs")
    if type(num_warps) is not int or num_warps not in (1, 2, 4):
        raise ValueError("Expected one, two or four warps")
    if block_v is not None and (type(block_v) is not int or block_v not in (16, 32, 64, 128)):
        raise ValueError("Expected a value tile of 16, 32, 64 or 128")
    if split_degree is not None and (
        type(split_degree) is not int or split_degree not in (4, 8, 16, 32, 64, 128, 256, 512)
    ):
        raise ValueError("Expected a supported degree band boundary")
    if type(rows_per_cta) is not int or rows_per_cta not in (1, 2, 4):
        raise ValueError("Expected one, two or four rows per CTA")
    if type(pack_degree) is not int or pack_degree not in (4, 8, 16, 32, 64):
        raise ValueError("Expected a packing degree limit of 4, 8, 16, 32 or 64")
    if rows_per_cta != 1 and split_degree is not None:
        raise ValueError("Choose either row packing or degree splitting")
    if block_qk is not None and (type(block_qk) is not int or block_qk not in (16, 32, 64)):
        raise ValueError("Expected a QK feature tile of 16, 32 or 64")
    if online_edges is not None and (type(online_edges) is not int or online_edges not in (32, 64, 128)):
        raise ValueError("Expected an online edge tile of 32, 64 or 128")
    if short_qk_tile is not None and (type(short_qk_tile) is not int or short_qk_tile not in (16, 32, 64)):
        raise ValueError("Expected a short-row QK tile of 16, 32 or 64")
    if type(parallel_edges) is not bool or (parallel_edges and online_edges is None):
        raise ValueError("Parallel edge tiles require an online edge size")
    if split_above is not None and (
        not parallel_edges or type(split_above) is not int or split_above not in (32, 64, 128, 256, 512)
    ):
        raise ValueError("Expected a parallel degree cutoff between 32 and 512")
    if online_edges is not None and split_degree is not None:
        raise ValueError("Choose either online edges or degree splitting")
    if type(merge_warps) is not int or merge_warps not in (1, 2, 4):
        raise ValueError("Expected one, two or four merge warps")
    if type(aligned_workspace) is not bool or (aligned_workspace and not parallel_edges):
        raise ValueError("Aligned workspace requires parallel edge tiles")
    if output_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected FP32 or BF16 attention output")
    width = values.shape[1]
    shape = (a.shape[0], width)
    if out is not None:
        indices = (edge_slots.slot_rows, edge_slots.row_slots) if edge_slots is not None else ()
        _validate_attention_output(out, shape, a.device, output_dtype,
                                   (a, b, values, offsets, cols, plan.row_ids, empty_rows, *indices))
    if not width:
        return torch.empty(shape, device=a.device, dtype=output_dtype) if out is None else out
    feature_tile = triton.next_power_of_2(a.shape[1])
    if block_qk is not None:
        feature_tile = min(block_qk, feature_tile)
    full_value_tile = triton.next_power_of_2(width)
    value_tile = full_value_tile
    if block_v is not None and triton.cdiv(width, block_v) <= 8:
        value_tile = min(block_v, value_tile)
    degree_tile = plan.band_tile
    online_tile = online_edges if online_edges is not None and degree_tile > online_edges else 0
    short_feature_tile = (min(short_qk_tile, triton.next_power_of_2(a.shape[1]))
                          if online_tile and short_qk_tile is not None else feature_tile)
    parallel_cutoff = max(online_edges or 0, split_above or 0)
    if edge_slots is not None and (
        not parallel_edges or edge_slots.edge_tile != online_edges or edge_slots.cutoff != parallel_cutoff
        or any(t.device != a.device or t.dtype != torch.int32 or t.ndim != 1 or not t.is_contiguous()
               for t in (edge_slots.slot_rows, edge_slots.row_slots))
    ):
        raise ValueError("Expected a matching CUDA edge slot plan")
    if edge_slots is not None and len(edge_slots.band_slots) != sum(
        tile > parallel_cutoff for tile, _, _ in plan.bands
    ):
        raise ValueError("Edge slot bands must match the row plan")
    tile_elements = (online_tile * max(feature_tile, full_value_tile) if online_tile
                     else degree_tile * max(feature_tile, value_tile))
    if tile_elements > 32768 or (plan.long_count and full_value_tile > 1024):
        probabilities = sampled_csr_softmax_bucketed(a, b, offsets, cols, plan, single_launch=True)
        return csr_spmm(offsets, cols, probabilities, values, output_dtype=output_dtype, out=out)
    separate_fill = empty_rows is None and active_count != a.shape[0]
    if out is None:
        allocate = torch.zeros if separate_fill else torch.empty
        out = allocate(shape, device=a.device, dtype=output_dtype)
    elif separate_fill:
        out.zero_()
    empty_count = empty_rows.numel() if empty_rows is not None else 0
    zero_tiles = triton.cdiv(empty_count, 16) * triton.cdiv(width, 128)
    pack_limit = min(pack_degree, 32768 // (rows_per_cta * max(short_feature_tile, value_tile)))
    if rows_per_cta == 1:
        pack_limit = 0
    if online_tile:
        pack_limit = min(pack_limit, online_tile)
    if online_tile or (plan.bands and plan.bands[0][0] <= pack_limit):
        grid, tiles, row_ends, grid_ends, first_row, first_slot, parts, merge_rows, merge_grid = _packed_grid_layout(
            plan.bands, rows_per_cta, pack_limit, online_tile if parallel_edges else 0, parallel_cutoff,
            edge_slots.band_slots if edge_slots is not None else None,
        )
        if edge_slots is not None and parts and (
            edge_slots.slot_rows.numel() != grid - first_slot
            or edge_slots.row_slots.numel() != plan.banded_count - first_row + 1
        ):
            raise ValueError("Edge slot counts must match the split bands")
        work_stride = triton.cdiv(width, 16) * 16 if aligned_workspace else 0
        slot_count = grid - first_slot if parts else 0
        stats_offset = slot_count * work_stride
        work = out.new_empty((slot_count, (work_stride or width) + 2), dtype=torch.float32) if parts else None
        with torch.cuda.device(a.device):
            _packed_attention[(grid + zero_tiles,)](
                a, b, values, offsets, cols, out, plan.row_ids, row_ends, grid_ends,
                tiles, rows_per_cta, pack_limit, a.shape[1], feature_tile, width, value_tile,
                a.shape[1]**-0.5, empty_rows if zero_tiles else None, empty_count, grid,
                online_tile, full_value_tile if online_tile else 0, work, first_slot, parallel_cutoff,
                edge_slots.slot_rows if work is not None and edge_slots is not None else None,
                edge_slots.row_slots if work is not None and edge_slots is not None else None, first_row,
                work_stride, stats_offset,
                A_PITCH=a.stride(0), B_PITCH=b.stride(0), V_PITCH=values.stride(0),
                SHORT_F=short_feature_tile if short_feature_tile != feature_tile else None, num_warps=num_warps,
            )
            if parts:
                _merge_attention_partials[(plan.banded_count - first_row,)](
                    work, plan.row_ids, out, merge_rows, merge_grid,
                    first_row, first_slot, parts, width, full_value_tile, work_stride, stats_offset,
                    edge_slots.row_slots if edge_slots is not None else None, num_warps=merge_warps,
                )
            _launch_long_rows(a, b, values, offsets, cols, out, plan)
        return out
    groups = ((plan.bands, num_warps),)
    if split_degree is not None:
        lower = tuple(band for band in plan.bands if band[0] <= split_degree)
        higher = plan.bands[len(lower):]
        groups = tuple((bands, warps) for bands, warps in ((lower, num_warps), (higher, 4)) if bands) or groups
    with torch.cuda.device(a.device):
        for group, (bands, warps) in enumerate(groups):
            row_begin = bands[0][1] if bands else 0
            tiles = tuple(size for size, _, _ in bands)
            ends = tuple(begin + count - row_begin for _, begin, count in bands)
            active = ends[-1] if ends else 0
            fill = zero_tiles if group == 0 else 0
            if active or fill:
                _dispatch_bands[(active + fill,)](
                    a, b, offsets, cols, out, plan.row_ids, ends, tiles, a.shape[1],
                    feature_tile, a.shape[1]**-0.5, values, width, value_tile,
                    empty_rows if fill else None, active, empty_count if fill else 0,
                    row_begin, A_PITCH=a.stride(0), B_PITCH=b.stride(0), V_PITCH=values.stride(0), num_warps=warps,
                )
        _launch_long_rows(a, b, values, offsets, cols, out, plan)
    return out


def _band_group(bands, above, upto):
    """Bands with above < tile <= upto, with row offsets relative to the first of them."""
    chosen = tuple(band for band in bands if above < band[0] <= upto)
    begin = chosen[0][1] if chosen else 0
    return begin, tuple((tile, first - begin, count) for tile, first, count in chosen)


@lru_cache(maxsize=128)
def _banded_launches(bands, nnz, whole_degree, pack_degree, whole_warps, stream_edges, stream_warps, merge_streams):
    """Launch geometry per degree class: (first row, grid, tiles, row ends, grid ends, pack limit, online, warps)."""
    whole_begin, whole = _band_group(bands, 0, whole_degree)
    stream_begin, stream = _band_group(bands, whole_degree, LONG_ROW_DEGREE)
    if merge_streams is None:
        padded = sum(tile * count for tile, _, count in stream)
        merge_streams = 16 * padded <= nnz or padded <= 4096
    groups = ((whole_begin, whole, pack_degree, 0, whole_warps),
              (stream_begin, stream, 0, stream_edges, stream_warps))
    if merge_streams and whole and stream:
        # One launch: bands above the streaming tile use the online path with the whole-row warps.
        groups = ((0, _band_group(bands, 0, LONG_ROW_DEGREE)[1], min(pack_degree, stream_edges),
                   stream_edges, whole_warps),)
    launches = []
    for begin, group, limit, online, warps in groups:
        if group:
            grid, tiles, row_ends, grid_ends, *_ = _packed_grid_layout(group, 4, limit, 0, 0, None)
            launches.append((begin, grid, tiles, row_ends, grid_ends, limit, online, warps))
    return tuple(launches)


def sampled_csr_attention_banded(a, b, values, offsets, cols, plan, *, empty_rows=None,
                                 output_dtype=torch.float32, out=None, whole_degree=None, pack_degree=None,
                                 whole_warps=1, stream_edges=32, stream_warps=2, merge_streams=None,
                                 long_edges=None, long_qk=None, long_warps=2):
    """Return softmax(QK) @ V with a launch per degree class.

    sampled_csr_attention gives every band the warp count of one launch. On
    graph masks the best count differs by an order of magnitude in degree, so
    this entry point splits the plan instead. Bands up to whole_degree reduce
    whole rows with whole_warps warps, four rows per CTA up to pack_degree.
    Longer bands stream stream_edges entries at a time with stream_warps
    warps. Rows above 1,024 entries use the chunked launches. Empty rows are
    zeroed inside the first launch when empty_rows or the plan lists them;
    otherwise the whole output is cleared first, which costs about as much as
    the attention itself on a wide output with few empty rows. Inputs follow
    sampled_csr_attention. Feature or value tiles above 512 use that function.
    By default one warp reduces whole rows of up to 4,096 padded elements
    (degree 64 at 64 features, 32 at 128) and packs rows up to 2,048 elements
    per CTA, the limits measured on an RTX 4090. merge_streams runs the
    streamed bands inside the whole-row launch. By default that happens when
    their padded entries are at most 1/16 of the mask, where a second launch
    costs more host time than its warp count saves, or at most 4,096.
    """
    _validate(a, b, offsets, cols, low_precision=True, allow_pitched=True)
    _validate_row_buckets(a, offsets, cols, plan)
    if (values.ndim != 2 or values.shape[0] != b.shape[0]
            or values.dtype not in (torch.float32, torch.bfloat16) or values.device != a.device
            or not _has_pitched_rows(values)):
        raise ValueError("Expected row-major FP32 or BF16 values on the feature device")
    active_count = plan.row_ids.numel()
    if empty_rows is None:
        empty_rows = plan.empty_rows
    if empty_rows is not None and (
        empty_rows.shape != (a.shape[0] - active_count,) or empty_rows.device != a.device
        or empty_rows.dtype != torch.int32 or not empty_rows.is_contiguous()
    ):
        raise ValueError("Expected matching contiguous CUDA int32 empty row IDs")
    if (whole_degree not in (None, 4, 8, 16, 32, 64, 128) or pack_degree not in (None, 0, 4, 8, 16, 32)
            or stream_edges not in (32, 64) or any(warps not in (1, 2, 4) for warps in
                                                   (whole_warps, stream_warps, long_warps))):
        raise ValueError("Expected supported degree classes and warp counts")
    if output_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("Expected FP32 or BF16 attention output")
    width = values.shape[1]
    shape = (a.shape[0], width)
    feature_tile = triton.next_power_of_2(a.shape[1])
    value_tile = triton.next_power_of_2(max(1, width))
    if not width or max(feature_tile, value_tile) > 512:
        return sampled_csr_attention(a, b, values, offsets, cols, plan, empty_rows=empty_rows,
                                     output_dtype=output_dtype, out=out)
    if out is not None:
        _validate_attention_output(out, shape, a.device, output_dtype,
                                   (a, b, values, offsets, cols, plan.row_ids, empty_rows, plan.long_slots))
    widest = max(feature_tile, value_tile)
    if whole_degree is None:
        whole_degree = max(4, min(64, 4096 // widest))
    whole_degree = min(whole_degree, 32768 // widest)
    if pack_degree is None:
        pack_degree = 2048 // (4 * widest)
    pack_degree = min(pack_degree if pack_degree >= 4 else 0, whole_degree)
    launches = _banded_launches(plan.bands, plan.nnz, whole_degree, pack_degree, whole_warps,
                                stream_edges, stream_warps, merge_streams)
    fused_fill = empty_rows is not None and bool(launches)
    separate_fill = active_count != a.shape[0] and not fused_fill
    if out is None:
        out = (torch.zeros if separate_fill else torch.empty)(shape, device=a.device, dtype=output_dtype)
    elif separate_fill:
        out.zero_()
    empty_count = empty_rows.numel() if fused_fill else 0
    zero_tiles = triton.cdiv(empty_count, 16) * triton.cdiv(width, 128)
    scale = a.shape[1]**-0.5
    with torch.cuda.device(a.device):
        for begin, grid, tiles, row_ends, grid_ends, limit, online, warps in launches:
            _packed_attention[(grid + zero_tiles,)](
                a, b, values, offsets, cols, out, plan.row_ids[begin:] if begin else plan.row_ids,
                row_ends, grid_ends,
                tiles, 4, limit, a.shape[1], feature_tile, width, value_tile, scale,
                empty_rows if zero_tiles else None, empty_count, grid, online, value_tile if online else 0,
                A_PITCH=a.stride(0), B_PITCH=b.stride(0), V_PITCH=values.stride(0), num_warps=warps,
            )
            zero_tiles = 0
        _launch_long_rows(a, b, values, offsets, cols, out, plan, edge_tile=long_edges, feature_tile=long_qk,
                          num_warps=long_warps)
    return out
