"""Single-row CUDA linear with deterministic FP32 split-K reduction."""

import torch
import triton
import triton.language as tl

from linear_splitk import _reduce, _validate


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
                   ROWS: tl.constexpr, BK: tl.constexpr, SPLITS: tl.constexpr, FAST_BULK: tl.constexpr):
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
        for tile in range(begin, tl.minimum(end, full_tiles)):
            acc = _gemv_accumulate(a, weight, acc, rows, tile * BK + lane, n, k, WEIGHT_STRIDE, False)
        if (begin <= full_tiles) & (full_tiles < end):
            acc = _gemv_accumulate(a, weight, acc, rows, full_tiles * BK + lane, n, k, WEIGHT_STRIDE, True)
    else:
        for tile in range(begin, end):
            acc = _gemv_accumulate(a, weight, acc, rows, tile * BK + lane, n, k, WEIGHT_STRIDE, True)
    value = tl.sum(acc, axis=1)
    tl.store(out + part.to(tl.int64) * n + rows, value, rows < n)



@torch.no_grad()
def pack_gemv_weight(weight):
    """Return a weight view with 128-byte-aligned row starts.

    Already aligned weights are returned unchanged. The padded lanes are
    outside the logical view and are never read by the GEMV kernel.
    """
    if (weight.ndim != 2 or not weight.is_cuda or weight.dtype not in (torch.float16, torch.bfloat16)
            or not (weight.is_contiguous() or (weight.stride(1) == 1 and weight.stride(0) >= weight.shape[1]))):
        raise ValueError("Expected CUDA FP16/BF16 weights with contiguous rows")
    n, k = weight.shape
    if not n or not k or (weight.stride(0) % 64 == 0 and weight.data_ptr() % 128 == 0):
        return weight
    padded_width = triton.cdiv(k, 64) * 64
    packed = weight.new_empty((n, padded_width))[:, :k]
    packed.copy_(weight)
    return packed


def _validate_gemv(a, weight, splits, rows_per_cta, block_k, num_warps, fast_bulk, out):
    if (type(splits) is not int or splits not in (1, 2, 4, 8, 16, 32, 64, 128)
            or type(rows_per_cta) is not int or rows_per_cta not in (1, 2, 4, 8)
            or type(block_k) is not int or block_k not in (128, 256, 512, 1024)
            or type(num_warps) is not int or num_warps not in (1, 2, 4, 8)
            or type(fast_bulk) is not bool):
        raise ValueError("Unsupported GEMV tiling or split count")
    m, n, k, output = _validate(a, weight, 64, 32, out, allow_weight_pitch=True)
    if m != 1:
        raise ValueError("Expected one input row")
    return n, k, output


def linear_gemv_split(a, weight, *, splits=16, rows_per_cta=2, block_k=256, num_warps=4, fast_bulk=False, out=None):
    """Compute single-row FP16/BF16 linear with FP32 accumulation."""
    n, k, output = _validate_gemv(a, weight, splits, rows_per_cta, block_k, num_warps, fast_bulk, out)
    if not n:
        return output
    if not k:
        return output.zero_()
    with torch.cuda.device(a.device):
        partial = a.new_empty((splits, n), dtype=torch.float32) if splits > 1 else output
        _gemv_partials[(triton.cdiv(n, rows_per_cta), splits)](
            a, weight, partial, n, k, weight.stride(0), rows_per_cta, block_k, splits, fast_bulk, num_warps=num_warps,
        )
        if splits > 1:
            _reduce[(triton.cdiv(n, 256),)](partial, output, n, splits, 256, num_warps=4)
    return output

def prepare_gemv_split(a, weight, *, splits=16, rows_per_cta=2, block_k=256, num_warps=4, fast_bulk=False, out=None):
    """Bind shared output and scratch buffers for repeated single-row linear.

    Update inputs in place. Calls overwrite the returned output. Keep the
    binding alive and order callers and consumers that use different streams.
    The bound tensor views have fixed shape and storage.
    """
    n, k, output = _validate_gemv(a, weight, splits, rows_per_cta, block_k, num_warps, fast_bulk, out)
    if not n:
        return lambda: output
    if not k:
        return output.zero_

    device = a.device
    output_view = output.detach()
    partial = a.new_empty((splits, n), dtype=torch.float32) if splits > 1 else output_view
    producer_args = (a.detach(), weight.detach(), partial, n, k, weight.stride(0), rows_per_cta, block_k, splits, fast_bulk)
    produce = _gemv_partials[(triton.cdiv(n, rows_per_cta), splits)]
    if splits > 1:
        reduce = _reduce[(triton.cdiv(n, 256),)]

        def launch():
            produce(*producer_args, num_warps=num_warps)
            reduce(partial, output_view, n, splits, 256, num_warps=4)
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
