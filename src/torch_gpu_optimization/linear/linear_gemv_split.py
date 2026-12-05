"""Single-row CUDA linear with deterministic FP32 split-K reduction."""

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _active_split_count, _reduce, _validate, pack_linear_rows


@triton.jit
def _gemv_accumulate(a, weight, acc, rows, depth, n, k, WEIGHT_STRIDE: tl.constexpr, MASK_K: tl.constexpr):
    if MASK_K:
        x = tl.load(a + depth, depth < k, 0).to(tl.float32)
        w = tl.load(weight + rows[:, None].to(tl.int64) * WEIGHT_STRIDE + depth[None, :],
                    (rows[:, None] < n) & (depth[None, :] < k), 0).to(tl.float32)
    else:
        x = tl.load(a + depth).to(tl.float32)
        w = tl.load(weight + rows[:, None].to(tl.int64) * WEIGHT_STRIDE + depth[None, :],
                    rows[:, None] < n, 0).to(tl.float32)
    return acc + w * x[None, :]


@triton.jit
def _gemv_partials(a, weight, out, n, k, WEIGHT_STRIDE: tl.constexpr,
                   ROWS: tl.constexpr, BK: tl.constexpr, SPLITS: tl.constexpr, FAST_BULK: tl.constexpr,
                   LOOP_STAGES: tl.constexpr, NORMALIZE_ZERO: tl.constexpr):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    part = tl.program_id(1)
    lane = tl.arange(0, BK)
    tiles = tl.cdiv(k, BK)
    span = tl.cdiv(tiles, SPLITS)
    begin = part * span
    end = tl.minimum((part + 1) * span, tiles)
    acc = tl.full((ROWS, BK), 0.0, tl.float32)
    if FAST_BULK:
        full_tiles = k // BK
        for tile in tl.range(begin, tl.minimum(end, full_tiles), num_stages=LOOP_STAGES):
            acc = _gemv_accumulate(a, weight, acc, rows, tile * BK + lane, n, k, WEIGHT_STRIDE, False)
        if (begin <= full_tiles) & (full_tiles < end):
            acc = _gemv_accumulate(a, weight, acc, rows, full_tiles * BK + lane, n, k, WEIGHT_STRIDE, True)
    else:
        for tile in tl.range(begin, end, num_stages=LOOP_STAGES):
            acc = _gemv_accumulate(a, weight, acc, rows, tile * BK + lane, n, k, WEIGHT_STRIDE, True)
    value = tl.sum(acc, axis=1)
    if NORMALIZE_ZERO:
        value = tl.where(value == 0.0, 0.0, value)
    tl.store(out + part.to(tl.int64) * n + rows, value, rows < n)



def pack_gemv_weight(weight):
    """Return a weight view with 128-byte-aligned row starts."""
    return pack_linear_rows(weight, alignment_bytes=128)


def _validate_gemv(a, weight, splits, rows_per_cta, block_k, num_warps, fast_bulk, loop_stages,
                   compact_splits, reduction_block, out):
    if (type(splits) is not int or splits not in (1, 2, 4, 8, 16, 32, 64, 128)
            or type(rows_per_cta) is not int or rows_per_cta not in (1, 2, 4, 8)
            or type(block_k) is not int or block_k not in (128, 256, 512, 1024)
            or type(num_warps) is not int or num_warps not in (1, 2, 4, 8)
            or type(fast_bulk) is not bool or type(compact_splits) is not bool):
        raise ValueError("Unsupported GEMV tiling or split count")
    if loop_stages is not None and (type(loop_stages) is not int or loop_stages not in (1, 2, 3, 4)):
        raise ValueError("Expected a GEMV loop pipeline depth between 1 and 4")
    if type(reduction_block) is not int or reduction_block not in (16, 32, 64, 128, 256):
        raise ValueError("Expected a reduction block size of 16, 32, 64, 128 or 256")
    m, n, k, output = _validate(a, weight, 64, 32, out, allow_weight_pitch=True)
    if m != 1:
        raise ValueError("Expected one input row")
    return n, k, output


def linear_gemv_split(a, weight, *, splits=16, rows_per_cta=2, block_k=256, num_warps=4,
                      fast_bulk=False, loop_stages=None, compact_splits=False, reduction_block=256,
                      out=None):
    """Compute single-row FP16/BF16 linear with FP32 accumulation.

    compact_splits omits empty K partitions and writes directly when one
    partition is active. reduction_block sets output elements per reduction
    CTA. Both may change FP32 summation order.
    """
    n, k, output = _validate_gemv(a, weight, splits, rows_per_cta, block_k, num_warps, fast_bulk,
                                  loop_stages, compact_splits, reduction_block, out)
    if not n:
        return output
    if not k:
        return output.zero_()
    active = _active_split_count(k, block_k, splits) if compact_splits else splits
    needs_reduction = active > 1
    with torch.cuda.device(a.device):
        partial = a.new_empty((active, n), dtype=torch.float32) if needs_reduction else output
        _gemv_partials[(triton.cdiv(n, rows_per_cta), active)](
            a, weight, partial, n, k, weight.stride(0), rows_per_cta, block_k, splits, fast_bulk,
            loop_stages, splits > 1 and not needs_reduction, num_warps=num_warps,
        )
        if needs_reduction:
            width = triton.next_power_of_2(active)
            _reduce[(triton.cdiv(n, reduction_block),)](
                partial, output, n, width, reduction_block, ACTIVE=active if active != width else None,
                NORMALIZE_ZERO=width < splits, num_warps=4,
            )
    return output

def prepare_gemv_split(a, weight, *, splits=16, rows_per_cta=2, block_k=256, num_warps=4,
                       fast_bulk=False, loop_stages=None, compact_splits=False, reduction_block=256,
                       out=None):
    """Bind shared output and scratch buffers for repeated single-row linear.

    Update inputs in place. Calls overwrite the returned output. Keep the
    binding alive and order callers and consumers that use different streams.
    The bound tensor views have fixed shape and storage. For compact_splits
    and reduction_block, see linear_gemv_split.
    """
    n, k, output = _validate_gemv(a, weight, splits, rows_per_cta, block_k, num_warps, fast_bulk,
                                  loop_stages, compact_splits, reduction_block, out)
    if not n:
        return lambda: output
    if not k:
        return output.zero_

    device = a.device
    output_view = output.detach()
    active = _active_split_count(k, block_k, splits) if compact_splits else splits
    needs_reduction = active > 1
    partial = a.new_empty((active, n), dtype=torch.float32) if needs_reduction else output_view
    producer_args = (a.detach(), weight.detach(), partial, n, k, weight.stride(0), rows_per_cta, block_k,
                     splits, fast_bulk, loop_stages, splits > 1 and not needs_reduction)
    produce = _gemv_partials[(triton.cdiv(n, rows_per_cta), active)]
    if needs_reduction:
        reduce = _reduce[(triton.cdiv(n, reduction_block),)]
        width = triton.next_power_of_2(active)

        def launch():
            produce(*producer_args, num_warps=num_warps)
            reduce(partial, output_view, n, width, reduction_block,
                   ACTIVE=active if active != width else None, NORMALIZE_ZERO=width < splits, num_warps=4)
    else:
        def launch():
            produce(*producer_args, num_warps=num_warps)

    def run():
        if torch.cuda.current_device() == device.index:
            launch()
        else:
            with torch.cuda.device(device):
                launch()
        return output

    return run
