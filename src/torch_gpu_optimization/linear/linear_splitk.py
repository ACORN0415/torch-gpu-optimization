"""Inference-only CUDA linear with optional deterministic split-K reduction."""

import math

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_gelu import _gelu


@triton.jit
def _dot_step(a, w, rows, cols, depth, m, n, k, a_pitch, w_pitch, result,
              MASK_K: tl.constexpr):
    row_mask = rows[:, None] < m
    col_mask = cols[None, :] < n
    if MASK_K:
        row_mask = row_mask & (depth[None, :] < k)
        col_mask = col_mask & (depth[:, None] < k)
    x = tl.load(a + rows[:, None].to(tl.int64) * a_pitch + depth[None, :], row_mask, 0)
    y = tl.load(w + cols[None, :].to(tl.int64) * w_pitch + depth[:, None], col_mask, 0)
    return tl.dot(x, y, result)


@triton.jit
def _dot(a, w, rows, cols, m, n, k, first, end,
         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, a_pitch=None, w_pitch=None,
         FULL_K: tl.constexpr = False):
    if a_pitch is None:
        a_pitch = k
    if w_pitch is None:
        w_pitch = k
    inner = tl.arange(0, BK)
    result = tl.full((BM, BN), 0, tl.float32)
    loop_end = tl.minimum(end, k // BK) if FULL_K else end
    for block in range(first, loop_end):
        result = _dot_step(a, w, rows, cols, block * BK + inner, m, n, k,
                           a_pitch, w_pitch, result, not FULL_K)
    if FULL_K:
        full = k // BK
        if first <= full and full < end:
            result = _dot_step(a, w, rows, cols, full * BK + inner, m, n, k,
                               a_pitch, w_pitch, result, True)
    return result


@triton.jit
def _grouped_tile(tile, n_tiles, m_tiles, GROUP_M: tl.constexpr):
    group = tile // (GROUP_M * n_tiles)
    first_row = group * GROUP_M
    live_rows = tl.minimum(GROUP_M, m_tiles - first_row)
    within = tile % (GROUP_M * n_tiles)
    return first_row + within % live_rows, within // live_rows


@triton.jit
def _partial(a, w, out, m, n, k, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             SPLITS: tl.constexpr, bias=None, GELU: tl.constexpr = None, residual=None,
             GROUP_M: tl.constexpr = 1, a_pitch=None, w_pitch=None, FULL_K: tl.constexpr = False, out_pitch=None, residual_pitch=None,
             BALANCED: tl.constexpr = False, ZERO_PARTIALS: tl.constexpr = False):
    tile = tl.program_id(0)
    n_tiles = tl.cdiv(n, BN)
    if GROUP_M == 1:
        row_tile = tile // n_tiles
        col_tile = tile % n_tiles
    else:
        row_tile, col_tile = _grouped_tile(tile, n_tiles, tl.cdiv(m, BM), GROUP_M)
    rows = row_tile * BM + tl.arange(0, BM)
    cols = col_tile * BN + tl.arange(0, BN)
    split = tl.program_id(1)
    blocks = tl.cdiv(k, BK)
    if BALANCED:
        base = blocks // SPLITS
        extra = blocks % SPLITS
        first = split * base + tl.minimum(split, extra)
        end = first + base + (split < extra).to(tl.int32)
    else:
        chunk = tl.cdiv(blocks, SPLITS)
        first = split * chunk
        end = tl.minimum(first + chunk, blocks)
    result = _dot(a, w, rows, cols, m, n, k, first, end, BM, BN, BK, a_pitch, w_pitch, FULL_K)
    if ZERO_PARTIALS:
        # Match adding the omitted positive-zero partials before the epilogue.
        result = tl.where(result == 0.0, 0.0, result)
    if bias is not None:
        tl.static_assert(SPLITS == 1)
        result += tl.load(bias + cols, cols < n, 0).to(tl.float32)[None, :]
    if GELU is not None:
        tl.static_assert(SPLITS == 1)
        rounded = result.to(out.dtype.element_ty).to(tl.float32)
        result = _gelu(rounded, GELU == "tanh")
    pitch = n if out_pitch is None else out_pitch
    index = (split.to(tl.int64) * m + rows[:, None]) * pitch + cols[None, :]
    valid = (rows[:, None] < m) & (cols[None, :] < n)
    if residual is not None:
        tl.static_assert(SPLITS == 1)
        skip_pitch = n if residual_pitch is None else residual_pitch
        skip_index = rows[:, None].to(tl.int64) * skip_pitch + cols[None, :]
        skip = tl.load(residual + skip_index, valid, 0).to(tl.float32)
        result = result.to(out.dtype.element_ty).to(tl.float32) + skip
    tl.store(out + index, result, valid)


@triton.jit
def _reduce(partial, out, size, SPLITS: tl.constexpr, BLOCK: tl.constexpr, n=None,
            out_pitch=None, GELU: tl.constexpr = None, residual=None, residual_pitch=None, bias=None, ACTIVE: tl.constexpr = None, NORMALIZE_ZERO: tl.constexpr = False):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLITS)
    valid = i[None, :] < size
    if ACTIVE is not None:
        valid = valid & (splits[:, None] < ACTIVE)
    values = tl.load(partial + splits[:, None].to(tl.int64) * size + i[None, :], valid, 0)
    dest = i if out_pitch is None else i // n * out_pitch + i % n
    result = tl.sum(values, axis=0)
    if NORMALIZE_ZERO:
        result = tl.where(result == 0.0, 0.0, result)
    if bias is not None:
        result += tl.load(bias + i % n, i < size, 0).to(tl.float32)
    if GELU is not None:
        rounded = result.to(out.dtype.element_ty).to(tl.float32)
        result = _gelu(rounded, GELU == "tanh")
    if residual is not None:
        skip_index = i // n * residual_pitch + i % n
        skip = tl.load(residual + skip_index, i < size, 0).to(tl.float32)
        result = result.to(out.dtype.element_ty).to(tl.float32) + skip
    tl.store(out + dest, result, i < size)


@triton.jit
def _compact_tail_offset(tile, prefix, m, n, row_lane, col_lane, BM: tl.constexpr, BN: tl.constexpr):
    n_tiles = tl.cdiv(n, BN)
    first_row = prefix // n_tiles * BM
    first_col = prefix % n_tiles * BN
    row_base = tile // n_tiles * BM
    col_base = tile % n_tiles * BN
    row_span = tl.minimum(BM, m - row_base)
    col_span = tl.minimum(BN, n - col_base)
    preceding_rows = (row_base - first_row).to(tl.int64)
    preceding_cols = col_base - tl.where(row_base == first_row, first_col, 0)
    tile_base = preceding_rows * n - tl.minimum(preceding_rows, BM) * first_col
    tile_base += preceding_cols.to(tl.int64) * row_span
    return tile_base + row_lane * col_span + col_lane


@triton.jit
def _tail_partial(a, w, out, workspace, m, n, k, prefix, tail, span,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLITS: tl.constexpr,
                  COMPACT: tl.constexpr, FULL_K: tl.constexpr, GROUP_M: tl.constexpr):
    job = tl.program_id(0)
    full = job < prefix
    local = tl.maximum(job - prefix, 0)
    split = local % SPLITS
    tail_tile = local // SPLITS
    tile = tl.where(full, job, prefix + tail_tile)
    n_tiles = tl.cdiv(n, BN)
    row_tile = tile // n_tiles
    col_tile = tile % n_tiles
    if GROUP_M > 1:
        # The reducer and compact workspace require the suffix to stay row-major.
        prefix_rows = prefix // n_tiles
        if row_tile < prefix_rows:
            row_tile, col_tile = _grouped_tile(tile, n_tiles, prefix_rows, GROUP_M)
    rows = row_tile * BM + tl.arange(0, BM)
    cols = col_tile * BN + tl.arange(0, BN)
    blocks = tl.cdiv(k, BK)
    chunk = tl.cdiv(blocks, SPLITS)
    first = tl.where(full, 0, split * chunk)
    end = tl.where(full, blocks, tl.minimum((split + 1) * chunk, blocks))
    result = _dot(a, w, rows, cols, m, n, k, first, end, BM, BN, BK, FULL_K=FULL_K)
    valid = (rows[:, None] < m) & (cols[None, :] < n)
    if full:
        tl.store(out + rows[:, None].to(tl.int64) * n + cols[None, :], result, valid)
    else:
        row_lane, col_lane = tl.arange(0, BM)[:, None], tl.arange(0, BN)[None, :]
        if COMPACT:
            offset = _compact_tail_offset(tile, prefix, m, n, row_lane, col_lane, BM, BN)
        else:
            offset = tail_tile.to(tl.int64) * (BM * BN) + row_lane * BN + col_lane
        tl.store(workspace + split.to(tl.int64) * span + offset, result, valid)


@triton.jit
def _tail_reduce(workspace, out, m, n, prefix, span,
                 BM: tl.constexpr, BN: tl.constexpr, SPLITS: tl.constexpr, COMPACT: tl.constexpr):
    local = tl.program_id(0)
    tile = prefix + local
    n_tiles = tl.cdiv(n, BN)
    lanes = tl.arange(0, BM * BN)
    row = tile // n_tiles * BM + lanes // BN
    col = tile % n_tiles * BN + lanes % BN
    valid = (row < m) & (col < n)
    if COMPACT:
        offset = _compact_tail_offset(tile, prefix, m, n, lanes // BN, lanes % BN, BM, BN)
    else:
        offset = local.to(tl.int64) * (BM * BN) + lanes
    splits = tl.arange(0, SPLITS).to(tl.int64)
    partial = tl.load(workspace + splits[:, None] * span + offset[None, :], valid[None, :], 0)
    tl.store(out + row.to(tl.int64) * n + col, tl.sum(partial, axis=0), valid)


@triton.jit
def _streamk_partial(a, w, out, workspace, m, n, k, TOTAL: tl.constexpr,
                     WORKERS: tl.constexpr, BLOCKS: tl.constexpr, NT: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                     WS_M: tl.constexpr, WS_N: tl.constexpr, FULL_K: tl.constexpr):
    worker = tl.program_id(0).to(tl.int64)
    begin = worker * TOTAL // WORKERS
    end = (worker + 1) * TOTAL // WORKERS
    cursor = begin
    row_lane = tl.arange(0, BM)
    col_lane = tl.arange(0, BN)
    while cursor < end:
        tile = cursor // BLOCKS
        first = cursor % BLOCKS
        stop = tl.minimum(end, (tile + 1) * BLOCKS)
        result_rows = tile // NT * BM + row_lane
        result_cols = tile % NT * BN + col_lane
        result = _dot(a, w, result_rows, result_cols, m, n, k, first, stop - tile * BLOCKS,
                      BM, BN, BK, FULL_K=FULL_K)
        valid = (result_rows[:, None] < m) & (result_cols[None, :] < n)
        if (first == 0) & (stop == (tile + 1) * BLOCKS):
            tl.store(out + result_rows[:, None] * n + result_cols[None, :], result, valid)
        else:
            slot = 2 * worker + (cursor != begin).to(tl.int64)
            lane = row_lane[:, None] * WS_N + col_lane[None, :]
            tl.store(workspace + slot * (WS_M * WS_N) + lane, result, valid)
        cursor = stop


@triton.jit
def _streamk_reduce(workspace, out, m, n, TOTAL: tl.constexpr, WORKERS: tl.constexpr,
                    BLOCKS: tl.constexpr, NT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                    OWNERS: tl.constexpr, WS_M: tl.constexpr, WS_N: tl.constexpr):
    boundary = tl.program_id(0).to(tl.int64) + 1
    begin = boundary * TOTAL // WORKERS
    preceding = (boundary - 1) * TOTAL // WORKERS
    tile = begin // BLOCKS
    if (begin % BLOCKS != 0) & ((preceding // BLOCKS != tile) | (preceding % BLOCKS == 0)):
        lo = tile * BLOCKS
        hi = lo + BLOCKS
        first = ((lo + 1) * WORKERS - 1) // TOTAL
        last = (hi * WORKERS - 1) // TOTAL
        owner = first + tl.arange(0, OWNERS)
        owner_begin = owner * TOTAL // WORKERS
        slots = owner * 2 + (owner_begin < lo).to(tl.int64)
        lane = tl.arange(0, BM * BN)
        row = tile // NT * BM + lane // BN
        col = tile % NT * BN + lane % BN
        valid = (row < m) & (col < n)
        workspace_lane = lane // BN * WS_N + lane % BN
        values = tl.load(workspace + slots[:, None] * (WS_M * WS_N) + workspace_lane[None, :],
                         (owner[:, None] <= last) & valid[None, :], 0)
        tl.store(out + row * n + col, tl.sum(values, axis=0), valid)


def _storage_alias(a, b):
    a_storage, b_storage = a.untyped_storage(), b.untyped_storage()
    a_start, b_start = a_storage.data_ptr(), b_storage.data_ptr()
    return (a_start < b_start + b_storage.nbytes()
            and b_start < a_start + a_storage.nbytes())


def _validate(a, weight, tile_n, tile_k, out, *, allow_weight_pitch=False, allow_input_pitch=False, allow_output_pitch=False, max_tile_k=64):
    if (a.ndim != 2 or weight.ndim != 2 or a.shape[1] != weight.shape[1]
            or not a.is_cuda or a.dtype not in (torch.float16, torch.bfloat16)
            or weight.device != a.device or weight.dtype != a.dtype
            or not (a.is_contiguous() or (
                allow_input_pitch and a.stride(1) == 1 and a.stride(0) >= a.shape[1]
            ))
            or not (weight.is_contiguous() or (
                allow_weight_pitch and weight.stride(1) == 1 and weight.stride(0) >= weight.shape[1]
            ))):
        raise ValueError("Expected CUDA FP16/BF16 matrices with compatible layout and shared K")
    if (type(tile_n) is not int or tile_n not in (16, 32, 64)
            or type(tile_k) is not int or tile_k not in (32, 64, max_tile_k)):
        raise ValueError("Unsupported output or reduction tile size")
    m, k = a.shape
    n = weight.shape[0]
    if out is None:
        output = a.new_empty((m, n))
    else:
        if (out.shape != (m, n) or out.dtype != a.dtype or out.device != a.device
                or not (out.is_contiguous() or (
                    allow_output_pitch and out.stride(1) == 1 and out.stride(0) >= n
                )) or _storage_alias(out, a) or _storage_alias(out, weight)):
            raise ValueError("Expected a non-aliasing output with compatible layout, dtype and device")
        output = out
    return m, n, k, output


@torch.no_grad()
def pack_linear_rows(tensor, *, alignment_bytes=256):
    """Return a logically identical FP16/BF16 view with aligned CUDA row starts.

    Returns the original tensor when already aligned or empty. Otherwise
    copies into new backing storage; later source writes do not propagate.
    """
    if type(alignment_bytes) is not int or alignment_bytes not in (128, 256):
        raise ValueError("Expected a row alignment of 128 or 256 bytes")
    if (tensor.ndim != 2 or not tensor.is_cuda or tensor.dtype not in (torch.float16, torch.bfloat16)
            or not (tensor.is_contiguous() or (tensor.stride(1) == 1 and tensor.stride(0) >= tensor.shape[1]))):
        raise ValueError("Expected a CUDA FP16/BF16 matrix with contiguous rows")
    rows, width = tensor.shape
    alignment = alignment_bytes // tensor.element_size()
    if not rows or not width or (tensor.stride(0) % alignment == 0
                                and tensor.data_ptr() % alignment_bytes == 0):
        return tensor
    padded = tensor.new_empty((rows, triton.cdiv(width, alignment) * alignment))
    return padded[:, :width].copy_(tensor)


def _active_split_count(k, tile_k, splits):
    blocks = triton.cdiv(k, tile_k)
    return triton.cdiv(blocks, triton.cdiv(blocks, splits))


def deep_splitk_config(m: int, n: int, k: int, sm_count: int):
    """Choose explicit linear_splitk settings for small-M, long-K inference.

    Target about 2.5 CTAs per SM, limiting partition count to leave at
    least 16 K tiles of work per full partition. Select once per shape.
    """
    if (any(type(value) is not int for value in (m, n, k, sm_count))
            or not (1 <= m <= 16 and n >= 1 and k >= 4096 and sm_count >= 1)):
        raise ValueError("Expected integer dimensions with 1–16 rows, positive N and SM count, and K >= 4096")
    tile_n, tile_k = 32, 64
    output_tiles = triton.cdiv(n, tile_n)
    target = 2.5 * sm_count / output_tiles
    desired = 1 << min(7, max(0, round(math.log2(target))))
    max_splits = 1 << ((k // (16 * tile_k)).bit_length() - 1)
    return dict(tile_n=tile_n, tile_k=tile_k, splits=min(desired, max_splits), compact_splits=True)


def linear_splitk(a, weight, *, splits=1, tile_n=64, tile_k=32, group_m=1, tile_m=16, stages=None, producer_warps=4, full_k=False, bias=None, gelu=None, residual=None, out=None, workspace=None, compact_splits=False, balanced_splits=False, direct_single_split=False, narrow_reduce=False, reduction_block=256):
    """Compute a @ weight.T with FP32 accumulation and input-dtype output.

    Optional out accepts padded rows with unit inner stride and must not alias inputs.
    group_m interleaves row tiles that consume the same weight tile.
    tile_m sets the number of output rows per tile.
    stages optionally overrides Triton's software pipeline depth.
    producer_warps changes the GEMM launch width while leaving reduction fixed.
    Input matrices can have padded row strides with unit inner strides.
    bias is added to the FP32 accumulation before the output rounding.
    gelu optionally applies "none" (exact) or "tanh" after rounding the linear result.
    residual is added after rounding the linear or GELU result.
    workspace optionally reuses contiguous FP32 partial storage for splits > 1.
    Workspace shape is (splits, M, N). With compact_splits and positive K,
    the first dimension is ceil(blocks / ceil(blocks / splits)) by default
    or min(blocks, splits) with balanced_splits, where blocks=ceil(K/tile_k).
    Balanced partition lengths differ by at most one tile. Concurrent calls
    require distinct workspace storage.
    direct_single_split writes straight to out if all K fits within one tile
    and no caller-owned workspace is supplied.
    narrow_reduce rounds the active partition count up to a power of two
    for the reducer when compact_splits omits a suffix. Its FP32 summation
    order may differ.
    reduction_block controls the output elements per reduction CTA and may
    change the FP32 summation order.
    full_k specializes the complete reduction tiles without K masks.
    """
    if type(splits) is not int or splits not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("Expected a power-of-two split count between 1 and 128")
    if type(tile_m) is not int or tile_m not in (16, 32, 64):
        raise ValueError("Expected a row tile size of 16, 32, or 64")
    if type(group_m) is not int or group_m not in (1, 2, 4, 8):
        raise ValueError("Expected a tile row group size of 1, 2, 4, or 8")
    if stages is not None and (type(stages) is not int or stages not in (1, 2, 3, 4, 5)):
        raise ValueError("Expected a pipeline depth between 1 and 5")
    if type(producer_warps) is not int or producer_warps not in (1, 2, 4, 8):
        raise ValueError("Expected 1, 2, 4 or 8 producer warps")
    if type(reduction_block) is not int or reduction_block not in (16, 32, 64, 128, 256):
        raise ValueError("Expected a reduction block size of 16, 32, 64, 128 or 256")
    if any(type(flag) is not bool for flag in (full_k, compact_splits, balanced_splits, direct_single_split, narrow_reduce)):
        raise ValueError("Expected boolean full_k and split scheduling settings")
    if gelu not in (None, "none", "tanh"):
        raise ValueError("Expected gelu=None, 'none' or 'tanh'")
    launch_options = {} if stages is None else {"num_stages": stages}
    m, n, k, output = _validate(a, weight, tile_n, tile_k, out,
                                    allow_input_pitch=True, allow_weight_pitch=True,
                                    allow_output_pitch=True, max_tile_k=128)
    if bias is not None:
        if (bias.shape != (n,) or bias.dtype != output.dtype or bias.device != output.device
                or not bias.is_contiguous() or _storage_alias(output, bias)):
            raise ValueError("Expected a contiguous non-aliasing bias matching the output columns")
    if residual is not None:
        if (residual.shape != output.shape or residual.dtype != output.dtype
                or residual.device != output.device or _storage_alias(output, residual)
                or not (residual.is_contiguous() or (
                    residual.stride(1) == 1 and residual.stride(0) >= n
                ))):
            raise ValueError("Expected a compatible non-aliasing residual")
    active = splits
    if compact_splits and k:
        active = min(triton.cdiv(k, tile_k), splits) if balanced_splits else _active_split_count(k, tile_k, splits)
    if workspace is not None:
        if (splits == 1 or workspace.shape != (active, m, n)
                or workspace.dtype != torch.float32 or workspace.device != output.device
                or not workspace.is_contiguous()
                or any(_storage_alias(workspace, t)
                       for t in (a, weight, output, bias, residual) if t is not None)):
            raise ValueError(f"Expected non-aliasing CUDA FP32 Split-K workspace of shape {(active, m, n)}")
    if not m or not n:
        return output
    if not k:
        if bias is None:
            return output.zero_() if residual is None else torch.add(residual, 0.0, out=output)
        term = bias if gelu is None else torch.nn.functional.gelu(bias, approximate=gelu)
        return output.copy_(term) if residual is None else torch.add(term, residual, out=output)
    elide_reducer = direct_single_split and splits > 1 and k <= tile_k and workspace is None
    kernel_splits = 1 if elide_reducer else splits
    if elide_reducer:
        active = 1
    out_pitch = output.stride(0) if not output.is_contiguous() else None
    residual_pitch = residual.stride(0) if residual is not None else None
    with torch.cuda.device(a.device):
        partial = output
        if kernel_splits > 1:
            partial = workspace if workspace is not None else a.new_empty((active, m, n), dtype=torch.float32)
        _partial[(triton.cdiv(m, tile_m) * triton.cdiv(n, tile_n), active)](
            a, weight, partial, m, n, k, tile_m, tile_n, tile_k, kernel_splits, GROUP_M=group_m,
            num_warps=producer_warps,
            a_pitch=a.stride(0) if not a.is_contiguous() else None,
            w_pitch=weight.stride(0) if not weight.is_contiguous() else None, FULL_K=full_k,
            out_pitch=out_pitch if kernel_splits == 1 else None,
            bias=bias if kernel_splits == 1 else None, GELU=gelu if kernel_splits == 1 else None, residual=residual if kernel_splits == 1 else None,
            residual_pitch=residual_pitch if kernel_splits == 1 else None,
            BALANCED=balanced_splits and kernel_splits > 1, ZERO_PARTIALS=elide_reducer,
            **launch_options,
        )
        if kernel_splits > 1:
            reduce_width = triton.next_power_of_2(active) if narrow_reduce else splits
            _reduce[(triton.cdiv(m * n, reduction_block),)](
                partial, output, m * n, reduce_width, reduction_block,
                n if out_pitch is not None or residual is not None or bias is not None else None,
                out_pitch, GELU=gelu, residual=residual, residual_pitch=residual_pitch, bias=bias,
                ACTIVE=active if active != reduce_width else None,
                NORMALIZE_ZERO=reduce_width < splits, num_warps=4,
            )
    return output


@torch.no_grad()
def prepare_deep_splitk(a, weight, *, splits=None, stages=None, producer_warps=4, reduction_block=256,
                        pack_input=False, out=None):
    """Bind small-M, long-K inference with aligned weights and reusable scratch.

    Update activation values in place. Treat weights as fixed for the life of
    the binding: unaligned weights are copied during preparation. If enabled,
    activation packing copies fresh values inside each call. Shapes and layouts
    stay fixed and every call overwrites the shared output and workspace.
    stages optionally overrides the producer pipeline depth.
    reduction_block selects the output elements per reduction CTA.
    Keep the binding alive until calls and graph replays complete. Order input
    producers and output consumers with stream dependencies across streams.
    """
    if type(pack_input) is not bool:
        raise ValueError("Expected a boolean pack_input setting")
    if stages is not None and (type(stages) is not int or stages not in (1, 2, 3, 4, 5)):
        raise ValueError("Expected a pipeline depth between 1 and 5")
    if type(producer_warps) is not int or producer_warps not in (1, 2, 4, 8):
        raise ValueError("Expected 1, 2, 4 or 8 producer warps")
    if type(reduction_block) is not int or reduction_block not in (16, 32, 64, 128, 256):
        raise ValueError("Expected a reduction block size of 16, 32, 64, 128 or 256")
    if out is not None and out.requires_grad:
        raise ValueError("Expected an inference output without gradients")
    m, n, k, output = _validate(a, weight, 32, 64, out, allow_input_pitch=True,
                                allow_weight_pitch=True, allow_output_pitch=True)
    device = a.device
    settings = deep_splitk_config(m, n, k, torch.cuda.get_device_properties(device).multi_processor_count)
    if splits is None:
        splits = settings["splits"]
    if type(splits) is not int or splits not in (1, 2, 4, 8, 16, 32, 64, 128):
        raise ValueError("Expected a power-of-two split count between 1 and 128")
    settings["splits"] = splits
    a, weight, bound_output = a.detach(), weight.detach(), output.detach()
    packed_weight = pack_linear_rows(weight)
    packed_a = pack_linear_rows(a) if pack_input else a
    workspace = None
    if splits > 1:
        active = _active_split_count(k, settings["tile_k"], splits)
        workspace = a.new_empty((active, m, n), dtype=torch.float32)

    def run():
        if packed_a is not a:
            packed_a.copy_(a)
        linear_splitk(packed_a, packed_weight, producer_warps=producer_warps, stages=stages,
                      reduction_block=reduction_block,
                      full_k=True, workspace=workspace, out=bound_output, **settings)
        return output

    return run


def _compact_tail_span(m, n, prefix, tile_n, tile_m=16):
    row, col = divmod(prefix, triton.cdiv(n, tile_n))
    remaining_rows = m - row * tile_m
    return remaining_rows * n - min(remaining_rows, tile_m) * col * tile_n


def linear_tail_splitk(a, weight, *, splits=4, tile_m=16, tile_n=64, tile_k=32,
                       wave_size=None, group_m=1, stages=None, full_k=False,
                       compact_workspace=False, out=None):
    """Split K only for output tiles in the final partial wave.

    compact_workspace stores valid output elements without tile padding.
    tile_m and stages control the row tile and producer pipeline depth.
    full_k handles complete K tiles separately from a masked final tile.
    group_m interleaves complete prefix rows while preserving the tail order.
    """
    if type(compact_workspace) is not bool or type(full_k) is not bool:
        raise ValueError("Expected boolean compact_workspace and full_k options")
    if type(splits) is not int or splits not in (1, 2, 4, 8, 16):
        raise ValueError("Expected a split count of 1, 2, 4, 8 or 16")
    if type(tile_m) is not int or tile_m not in (16, 32, 64):
        raise ValueError("Expected a row tile size of 16, 32, or 64")
    if type(group_m) is not int or group_m not in (1, 2, 4, 8):
        raise ValueError("Expected a tile row group size of 1, 2, 4, or 8")
    if stages is not None and (type(stages) is not int or stages not in (1, 2, 3, 4, 5)):
        raise ValueError("Expected a pipeline depth between 1 and 5")
    launch_options = {} if stages is None else {"num_stages": stages}
    m, n, k, output = _validate(a, weight, tile_n, tile_k, out)
    if wave_size is None:
        wave_size = torch.cuda.get_device_properties(a.device).multi_processor_count
    if type(wave_size) is not int or wave_size <= 0:
        raise ValueError("Expected a positive wave size")
    if not m or not n:
        return output
    if not k:
        return output.zero_()
    tiles = triton.cdiv(m, tile_m) * triton.cdiv(n, tile_n)
    prefix, tail = divmod(tiles, wave_size)
    prefix *= wave_size
    if not tail or splits == 1 or triton.cdiv(k, tile_k) == 1:
        with torch.cuda.device(a.device):
            _partial[(tiles, 1)](a, weight, output, m, n, k, tile_m, tile_n, tile_k, 1,
                                  GROUP_M=group_m, FULL_K=full_k, num_warps=4, **launch_options)
        return output
    with torch.cuda.device(a.device):
        span = _compact_tail_span(m, n, prefix, tile_n, tile_m) if compact_workspace else tail * tile_m * tile_n
        workspace = a.new_empty((splits, span), dtype=torch.float32)
        _tail_partial[(prefix + tail * splits,)](
            a, weight, output, workspace, m, n, k, prefix, tail, span,
            tile_m, tile_n, tile_k, splits, compact_workspace, full_k, group_m, num_warps=4,
            **launch_options,
        )
        _tail_reduce[(tail,)](
            workspace, output, m, n, prefix, span, tile_m, tile_n, splits, compact_workspace, num_warps=4,
        )
    return output


def linear_streamk(a, weight, *, programs=None, tile_m=16, tile_n=64, tile_k=32, stages=None,
                   full_k=False, compact_workspace=False, out=None):
    """Balance the aggregate K-block work across a fixed CTA grid.

    Whole tiles write directly. Tiles split across CTA boundaries reduce
    partials in a second deterministic launch. A compact workspace limits
    each slot to the largest valid tile rectangle in the output.
    tile_m and stages set the tile height and optional producer pipeline depth.
    full_k handles complete K tiles separately from a masked final tile.
    """
    if type(compact_workspace) is not bool or type(full_k) is not bool:
        raise ValueError("Expected boolean compact_workspace and full_k options")
    if type(tile_m) is not int or tile_m not in (16, 32, 64):
        raise ValueError("Expected a row tile size of 16, 32, or 64")
    if stages is not None and (type(stages) is not int or stages not in (1, 2, 3, 4, 5)):
        raise ValueError("Expected a pipeline depth between 1 and 5")
    launch_options = {} if stages is None else {"num_stages": stages}
    m, n, k, output = _validate(a, weight, tile_n, tile_k, out)
    if programs is None:
        programs = torch.cuda.get_device_properties(a.device).multi_processor_count
    if type(programs) is not int or programs <= 0:
        raise ValueError("Expected a positive stream-K program count")
    if not m or not n:
        return output
    if not k:
        return output.zero_()
    nt = triton.cdiv(n, tile_n)
    tiles = triton.cdiv(m, tile_m) * nt
    blocks = triton.cdiv(k, tile_k)
    total = tiles * blocks
    programs = min(programs, total)
    with torch.cuda.device(a.device):
        if programs == 1 or tiles % programs == 0 or blocks == 1:
            _partial[(tiles, 1)](a, weight, output, m, n, k, tile_m, tile_n, tile_k, 1,
                                  FULL_K=full_k, num_warps=4, **launch_options)
            return output
        owners = triton.next_power_of_2(min(programs, triton.cdiv(programs, tiles) + 2))
        if owners * tile_m * tile_n > 1_048_576:
            raise ValueError("Stream-K reduction tile exceeds the Triton limit; use fewer programs")
        workspace_rows = min(m, tile_m) if compact_workspace else tile_m
        workspace_cols = min(n, tile_n) if compact_workspace else tile_n
        workspace = a.new_empty((programs, 2, workspace_rows, workspace_cols), dtype=torch.float32)
        _streamk_partial[(programs,)](
            a, weight, output, workspace, m, n, k, total, programs, blocks, nt, tile_m, tile_n, tile_k,
            workspace_rows, workspace_cols, full_k, num_warps=4, **launch_options,
        )
        _streamk_reduce[(programs - 1,)](
            workspace, output, m, n, total, programs, blocks, nt, tile_m, tile_n, owners,
            workspace_rows, workspace_cols, num_warps=4,
        )
    return output


def prepare_linear(a, weight, *, bias=None, gelu=None, residual=None, tile_n=32, tile_k=64, out=None):
    """Bind CUDA tensors for repeated inference with one GEMM launch.

    Bias, if given, is added in FP32 before casting to the output dtype.
    Set gelu to "none" (erf) or "tanh" to activate the rounded linear output.
    A residual, if given, is added after rounding the linear or GELU output.
    Update input values in place between calls. The binding uses fixed shapes
    and storage; do not resize or rebind the tensors. Each call overwrites the
    same output. Retain the binding and its buffers until GPU work completes.
    On multiple streams, order input producers, calls and output consumers
    with stream dependencies. One-time preparation does not include JIT warmup.
    """
    m, n, k, output = _validate(a, weight, tile_n, tile_k, out)
    if gelu not in (None, "none", "tanh"):
        raise ValueError("Expected gelu=None, gelu='none' or gelu='tanh'")
    if bias is not None:
        if (bias.shape != (n,) or bias.dtype != a.dtype or bias.device != a.device
                or not bias.is_contiguous() or _storage_alias(output, bias)):
            raise ValueError("Expected a contiguous, non-aliasing bias of the same dtype and device")
        bias = bias.detach()
    if residual is not None:
        if (residual.shape != output.shape or residual.dtype != a.dtype or residual.device != a.device
                or not residual.is_contiguous() or _storage_alias(output, residual)):
            raise ValueError("Expected a contiguous, non-aliasing residual matching the output")
        residual = residual.detach()
    if not m or not n:
        return lambda: output
    if not k:
        if residual is not None:
            def empty_residual():
                if bias is None:
                    return torch.add(residual, 0.0, out=output)
                term = bias if gelu is None else torch.nn.functional.gelu(bias, approximate=gelu)
                return torch.add(term, residual, out=output)

            return empty_residual
        if bias is None:
            return output.zero_
        if gelu is not None:
            return lambda: output.copy_(torch.nn.functional.gelu(bias, approximate=gelu))
        return lambda: output.copy_(bias)

    # Own the kernel views so metadata changes to the caller's tensor object
    # do not change the bound layout.
    device = a.device
    args = (a.detach(), weight.detach(), output.detach(), m, n, k, 16, tile_n, tile_k, 1, bias, gelu, residual)
    launch = _partial[(triton.cdiv(m, 16) * triton.cdiv(n, tile_n), 1)]

    def run():
        if torch.cuda.current_device() == device.index:
            launch(*args, num_warps=4)
        else:
            with torch.cuda.device(device):
                launch(*args, num_warps=4)
        return output

    return run
