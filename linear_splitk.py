"""Inference-only CUDA linear with optional deterministic split-K reduction."""

import torch
import triton
import triton.language as tl

from linear_gelu import _gelu


@triton.jit
def _partial(a, w, out, m, n, k, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             SPLITS: tl.constexpr, bias=None, GELU: tl.constexpr = None, residual=None):
    tile = tl.program_id(0)
    n_tiles = tl.cdiv(n, BN)
    rows = tile // n_tiles * BM + tl.arange(0, BM)
    cols = tile % n_tiles * BN + tl.arange(0, BN)
    split = tl.program_id(1)
    inner = tl.arange(0, BK)
    blocks = tl.cdiv(k, BK)
    chunk = tl.cdiv(blocks, SPLITS)
    result = tl.full((BM, BN), 0, tl.float32)
    for block in range(split * chunk, tl.minimum((split + 1) * chunk, blocks)):
        depth = block * BK + inner
        x = tl.load(a + rows[:, None].to(tl.int64) * k + depth[None, :],
                    (rows[:, None] < m) & (depth[None, :] < k), 0)
        y = tl.load(w + cols[None, :].to(tl.int64) * k + depth[:, None],
                    (cols[None, :] < n) & (depth[:, None] < k), 0)
        result = tl.dot(x, y, result)
    if bias is not None:
        tl.static_assert(SPLITS == 1)
        result += tl.load(bias + cols, cols < n, 0).to(tl.float32)[None, :]
    if GELU is not None:
        tl.static_assert(SPLITS == 1)
        rounded = result.to(out.dtype.element_ty).to(tl.float32)
        result = _gelu(rounded, GELU == "tanh")
    index = (split.to(tl.int64) * m + rows[:, None]) * n + cols[None, :]
    valid = (rows[:, None] < m) & (cols[None, :] < n)
    if residual is not None:
        tl.static_assert(SPLITS == 1)
        skip = tl.load(residual + index, valid, 0).to(tl.float32)
        result = result.to(out.dtype.element_ty).to(tl.float32) + skip
    tl.store(out + index, result, valid)


@triton.jit
def _reduce(partial, out, size, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    splits = tl.arange(0, SPLITS)
    values = tl.load(partial + splits[:, None].to(tl.int64) * size + i[None, :],
                     i[None, :] < size, 0)
    tl.store(out + i, tl.sum(values, axis=0), i < size)


def _storage_alias(a, b):
    a_storage, b_storage = a.untyped_storage(), b.untyped_storage()
    a_start, b_start = a_storage.data_ptr(), b_storage.data_ptr()
    return (a_start < b_start + b_storage.nbytes()
            and b_start < a_start + a_storage.nbytes())


def _validate(a, weight, tile_n, tile_k, out):
    if (a.ndim != 2 or weight.ndim != 2 or a.shape[1] != weight.shape[1]
            or not a.is_cuda or a.dtype not in (torch.float16, torch.bfloat16)
            or weight.device != a.device or weight.dtype != a.dtype
            or not a.is_contiguous() or not weight.is_contiguous()):
        raise ValueError("Expected contiguous CUDA FP16/BF16 matrices with shared K")
    if (type(tile_n) is not int or tile_n not in (16, 32, 64)
            or type(tile_k) is not int or tile_k not in (32, 64)):
        raise ValueError("Unsupported output or reduction tile size")
    m, k = a.shape
    n = weight.shape[0]
    if out is None:
        output = a.new_empty((m, n))
    else:
        if (out.shape != (m, n) or out.dtype != a.dtype or out.device != a.device
                or not out.is_contiguous() or _storage_alias(out, a) or _storage_alias(out, weight)):
            raise ValueError("Expected a contiguous, non-aliasing output of the same dtype and device")
        output = out
    return m, n, k, output


def linear_splitk(a, weight, *, splits=1, tile_n=64, tile_k=32, out=None):
    """Compute a @ weight.T with FP32 accumulation and input-dtype output.

    Optional out must be contiguous and must not share storage with the inputs.
    """
    if type(splits) is not int or splits not in (1, 2, 4, 8, 16):
        raise ValueError("Expected a split count of 1, 2, 4, 8 or 16")
    m, n, k, output = _validate(a, weight, tile_n, tile_k, out)
    if not m or not n:
        return output
    if not k:
        return output.zero_()
    with torch.cuda.device(a.device):
        partial = a.new_empty((splits, m, n), dtype=torch.float32) if splits > 1 else output
        _partial[(triton.cdiv(m, 16) * triton.cdiv(n, tile_n), splits)](
            a, weight, partial, m, n, k, 16, tile_n, tile_k, splits, num_warps=4,
        )
        if splits > 1:
            _reduce[(triton.cdiv(m * n, 256),)](partial, output, m * n, splits, 256, num_warps=4)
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
