"""Dense INT8 Tensor Core linear with FP32 scales and bias."""

import torch
import triton
import triton.language as tl


@triton.jit
def _linear_int8(a, w, scale_a, scale_w, bias, out, M: tl.constexpr, N: tl.constexpr,
                 K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 EXACT: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    col_tiles = tl.cdiv(N, BN)
    rows = (pid // col_tiles) * BM + tl.arange(0, BM)
    cols = (pid % col_tiles) * BN + tl.arange(0, BN)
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
        with torch.cuda.device(a.device):
            _linear_int8[(triton.cdiv(m, bm) * triton.cdiv(n, bn),)](
                a, w, scale_a, scale_w, bias, out, m, n, k, bm, bn, bk, integer_output,
                num_warps=4, enable_fp_fusion=False,
            )
    return out
