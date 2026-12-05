"""Dense INT8 Tensor Core linear with FP32 scales and bias."""

import torch
import triton
import triton.language as tl


@triton.jit
def _linear_int8(a, w, scale_a, scale_w, bias, out, M: tl.constexpr, N: tl.constexpr,
                 K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 EXACT: tl.constexpr, FLAT: tl.constexpr = False):
    if FLAT:
        pid = tl.program_id(0).to(tl.int64)
        row_tiles = tl.cdiv(M, BM)
        tile_m, tile_n = pid % row_tiles, pid // row_tiles
    else:
        tile_m = tl.program_id(0).to(tl.int64)
        tile_n = tl.program_id(1).to(tl.int64)
    rows = tile_m * BM + tl.arange(0, BM)
    cols = tile_n * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.int32)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + rk
        x = tl.load(a + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), 0)
        y = tl.load(w + cols[:, None] * K + k[None, :], (cols[:, None] < N) & (k[None, :] < K), 0)
        acc = tl.dot(x, tl.trans(y), acc)
    if EXACT:
        result = acc
    else:
        sa = tl.load(scale_a + rows, rows < M, 0)
        sw = tl.load(scale_w + cols, cols < N, 0)
        b = tl.load(bias + cols, cols < N, 0)
        result = acc.to(tl.float32) * sa[:, None] * sw[None, :] + b[None, :]
    tl.store(out + rows[:, None] * N + cols[None, :], result, (rows[:, None] < M) & (cols[None, :] < N))


def linear_int8(a, w, scale_a, scale_w, bias, *, tile=(32, 64, 64), integer_output=False):
    """Multiply contiguous prequantized matrices, returning BF16 or raw INT32 accumulators."""
    if a.ndim != 2 or w.ndim != 2 or a.shape[1] != w.shape[1] or not 1 <= a.shape[1] <= 131071:
        raise ValueError("Expected matrices with a shared reduction dimension in [1, 131071]")
    m, k = a.shape
    n = w.shape[0]
    if scale_a.shape != (m,) or scale_w.shape != (n,) or bias.shape != (n,):
        raise ValueError("Expected one scale per activation row and one scale and bias per output channel")
    for t, dtype in ((a, torch.int8), (w, torch.int8),
                     (scale_a, torch.float32), (scale_w, torch.float32), (bias, torch.float32)):
        if t.dtype != dtype or not t.is_cuda or t.device != a.device or not t.is_contiguous():
            raise ValueError("Expected contiguous CUDA INT8 inputs and FP32 scales and bias on the same device")
    bm, bn, bk = tile
    if bm not in (16, 32, 64) or bn not in (32, 64, 128) or bk not in (32, 64, 128):
        raise ValueError("Unsupported Tensor Core tile dimensions")
    out = torch.empty((m, n), device=a.device, dtype=torch.int32 if integer_output else torch.bfloat16)
    if m and n:
        row_tiles, col_tiles = triton.cdiv(m, bm), triton.cdiv(n, bn)
        flat = col_tiles > 65535
        grid = (row_tiles * col_tiles,) if flat else (row_tiles, col_tiles)
        with torch.cuda.device(a.device):
            _linear_int8[grid](
                a, w, scale_a, scale_w, bias, out, m, n, k, bm, bn, bk, integer_output, flat,
                num_warps=4, enable_fp_fusion=False,
            )
    return out


@triton.jit
def _int8_scale(peak):
    return tl.where(peak == 0, 1.0, tl.maximum(peak * (1.0 / 127.0), 1.1754943508222875e-38))


@triton.jit
def _round_and_clamp_int8(x, scale):
    rounded = tl.extra.cuda.libdevice.rint(tl.div_rn(x, scale))
    return tl.minimum(tl.maximum(rounded, -127.0), 127.0).to(tl.int8)


@triton.jit
def _quantize_vector(x):
    scale = _int8_scale(tl.max(tl.abs(x), 0))
    return _round_and_clamp_int8(x, scale), scale


@triton.jit
def _quantize_rows(a, channel_scale, q, scales, K: tl.constexpr, BLOCK: tl.constexpr,
                   SMOOTH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    x = tl.load(a + row * K + col, col < K, 0).to(tl.float32)
    if SMOOTH:
        inverse = tl.load(channel_scale + col, col < K, 1.0)
        x = x * inverse
    qx, scale = _quantize_vector(x)
    tl.store(q + row * K + col, qx, col < K)
    tl.store(scales + row, scale)


def quantize_rows_int8(a, *, inverse_channel_scale=None):
    """Quantize finite BF16 or FP32 rows, optionally after channel rescaling.

    If provided, inverse_channel_scale must contain positive, finite FP32
    factors whose product with the activation is finite.
    """
    if (a.ndim != 2 or not a.is_cuda or not a.is_contiguous()
            or a.dtype not in (torch.bfloat16, torch.float32)):
        raise ValueError("Expected a contiguous CUDA BF16 or FP32 matrix")
    m, k = a.shape
    if not 1 <= k <= 65536:
        raise ValueError("Activation width must be in [1, 65536]")
    if inverse_channel_scale is not None and (
        inverse_channel_scale.shape != (k,) or inverse_channel_scale.dtype != torch.float32
        or inverse_channel_scale.device != a.device or not inverse_channel_scale.is_contiguous()
    ):
        raise ValueError("Expected one contiguous CUDA FP32 factor per activation channel")
    q = torch.empty_like(a, dtype=torch.int8)
    scales = torch.empty((m,), device=a.device, dtype=torch.float32)
    if m:
        with torch.cuda.device(a.device):
            _quantize_rows[(m,)](
                a, inverse_channel_scale, q, scales, k, triton.next_power_of_2(k),
                inverse_channel_scale is not None, num_warps=8 if k > 4096 else 4,
            )
    return q, scales

@triton.jit
def _single_linear(a, w, inverse, sw, bias, out, N: tl.constexpr, K: tl.constexpr,
                   BN: tl.constexpr, BK: tl.constexpr, SMOOTH: tl.constexpr):
    col = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    x = tl.load(a + k, k < K, 0).to(tl.float32)
    if SMOOTH:
        x *= tl.load(inverse + k, k < K, 1.0)
    q, sa = _quantize_vector(x)
    weight = tl.load(w + col[:, None] * K + k[None, :], (col[:, None] < N) & (k[None, :] < K), 0)
    dot = tl.sum(weight.to(tl.int32) * q[None, :].to(tl.int32), axis=1)
    scale = tl.load(sw + col, col < N, 0)
    b = tl.load(bias + col, col < N, 0)
    tl.store(out + col, dot.to(tl.float32) * sa * scale + b, col < N)


def linear_int8_single(a, w, sw, bias, *, inverse_channel_scale=None, tile=8):
    """Quantize one finite BF16 row and apply a prequantized linear in one launch.

    Optional inverse channel scales must be positive and finite, and their
    product with the activation must remain finite.
    """
    if (a.ndim != 2 or a.shape[0] != 1 or w.ndim != 2
            or a.shape[1] != w.shape[1] or not 1 <= a.shape[1] <= 4096 or tile not in (4, 8, 16)):
        raise ValueError("Expected one activation row and matching weight width up to 4096")
    n, k = w.shape
    layout = [(a, torch.bfloat16, (1, k)), (w, torch.int8, (n, k)),
              (sw, torch.float32, (n,)), (bias, torch.float32, (n,))]
    if inverse_channel_scale is not None:
        layout.append((inverse_channel_scale, torch.float32, (k,)))
    for tensor, dtype, shape in layout:
        if (tensor.dtype != dtype or tensor.shape != shape or not tensor.is_cuda
                or tensor.device != a.device or not tensor.is_contiguous()):
            raise ValueError("Unexpected CUDA dtype, device or layout")
    out = torch.empty((1, n), device=a.device, dtype=torch.bfloat16)
    if n:
        with torch.cuda.device(a.device):
            _single_linear[(triton.cdiv(n, tile),)](
                a, w, inverse_channel_scale, sw, bias, out, n, k, tile,
                triton.next_power_of_2(k), inverse_channel_scale is not None,
                num_warps=4, enable_fp_fusion=False,
            )
    return out
