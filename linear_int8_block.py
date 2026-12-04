"""Group-scaled dense INT8 inference experiment."""

import torch
import triton
import triton.language as tl


@triton.jit
def _block_linear(a, w, sa, sw, out, M: tl.constexpr, N: tl.constexpr,
                  K: tl.constexpr, G: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                  TRANSPOSED_SCALES: tl.constexpr, ROW_WEIGHT: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    c = tl.program_id(1).to(tl.int64) * BN + tl.arange(0, BN)
    lane = tl.arange(0, 64)
    acc = tl.zeros((BM, BN), tl.float32)
    for group in range(K // G):
        partial = tl.zeros((BM, BN), tl.int32)
        for block in tl.static_range(G // 64):
            k = group * G + block * 64 + lane
            x = tl.load(a + r[:, None] * K + k[None, :], r[:, None] < M, 0)
            y = tl.load(w + c[:, None] * K + k[None, :], c[:, None] < N, 0)
            partial = tl.dot(x, tl.trans(y), partial)
        sx = tl.load(sa + r * (K // G) + group, r < M, 0)
        contribution = partial.to(tl.float32) * sx[:, None]
        if not ROW_WEIGHT:
            if TRANSPOSED_SCALES:
                sy = tl.load(sw + group * N + c, c < N, 0)
            else:
                sy = tl.load(sw + c * (K // G) + group, c < N, 0)
            contribution *= sy[None, :]
        acc += contribution
    if ROW_WEIGHT:
        sy = tl.load(sw + c, c < N, 0)
        acc *= sy[None, :]
    tl.store(out + r[:, None] * N + c[None, :], acc, (r[:, None] < M) & (c[None, :] < N))


def block_linear(a, w, sa, sw, *, group=128, tile=(32, 64), num_warps=4, transposed_scales=False, rowwise_weights=False):
    """Apply per-group FP32 scales.

    Weight scales are [N, K / group] by default or [K / group, N] when
    transposed_scales is enabled. With rowwise_weights, they are [N].
    """
    if (a.ndim != 2 or w.ndim != 2 or group not in (64, 128, 256)
            or a.shape[1] != w.shape[1] or not a.shape[1] or a.shape[1] % group):
        raise ValueError("Expected matching matrices with a reduction width divisible by the group size")
    m, k = a.shape
    n = w.shape[0]
    if rowwise_weights and transposed_scales:
        raise ValueError("Group-major scales require per-group weight scales")
    weight_shape = (k // group, n) if transposed_scales else (n, k // group)
    if rowwise_weights:
        weight_shape = (n,)
    if sa.shape != (m, k // group) or sw.shape != weight_shape:
        raise ValueError("Expected one scale per row and reduction group")
    if transposed_scales and sw.numel() > 2**31:
        raise ValueError("Group-major weight scales exceed the supported index range")
    for tensor, dtype in ((a, torch.int8), (w, torch.int8), (sa, torch.float32), (sw, torch.float32)):
        if not tensor.is_cuda or tensor.device != a.device or tensor.dtype != dtype or not tensor.is_contiguous():
            raise ValueError("Expected contiguous CUDA INT8 matrices and FP32 scales on the same device")
    bm, bn = tile
    if bm not in (16, 32, 64) or bn not in (32, 64, 128) or triton.cdiv(n, bn) > 65535 or num_warps not in (4, 8):
        raise ValueError("Unsupported CUDA tile or grid")
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    if m and n:
        with torch.cuda.device(a.device):
            _block_linear[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
                a, w, sa, sw, out, m, n, k, group, bm, bn, transposed_scales, rowwise_weights,
                num_warps=num_warps, enable_fp_fusion=False,
            )
    return out
