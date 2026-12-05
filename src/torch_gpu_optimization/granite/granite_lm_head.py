"""Triton BF16 single-token vocabulary projection with a scaled store."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _scaled_lm_head(x, w, out, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr,
                    BK: tl.constexpr, RECIPROCAL: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BN + tl.arange(0, BN)
    channel = tl.arange(0, BK)
    a = tl.load(x + channel, channel < K, 0).to(tl.float32)
    weight = tl.load(w + row[:, None] * K + channel[None, :],
                     (row[:, None] < N) & (channel[None, :] < K), 0).to(tl.float32)
    rounded = tl.sum(weight * a[None, :], 1).to(tl.bfloat16).to(tl.float32)
    tl.store(out + row, rounded * RECIPROCAL, row < N)


def scaled_lm_head(hidden, head, divisor, *, tile=8):
    """Project one BF16 row and retain the BF16 rounding before logit scaling."""
    w = head.weight
    if (torch.is_grad_enabled() or not isinstance(divisor, (float, int)) or not math.isfinite(divisor)
            or divisor == 0 or hidden.shape != (1, 1, w.shape[1]) or not hidden.is_cuda or not hidden.is_contiguous()
            or not w.is_contiguous() or w.device != hidden.device or head.bias is not None
            or hidden.dtype != torch.bfloat16 or w.dtype != hidden.dtype
            or not 1 <= w.shape[1] <= 4096 or w.shape[0] == 0):
        return head(hidden) / divisor
    if tile not in (4, 8, 16):
        raise ValueError("Unsupported vocabulary tile")
    n, k = w.shape
    out = torch.empty((1, 1, n), dtype=hidden.dtype, device=hidden.device)
    with torch.cuda.device(hidden.device):
        _scaled_lm_head[(triton.cdiv(n, tile),)](
            hidden, w, out, n, k, tile, triton.next_power_of_2(k), 1.0 / divisor,
            num_warps=4, enable_fp_fusion=False,
        )
    return out
