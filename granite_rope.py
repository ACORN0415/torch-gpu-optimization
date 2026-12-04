"""Single-token BF16 rotary embeddings for packed Granite attention."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate_qk(q, k, cos, sin, out, QH: tl.constexpr, KH: tl.constexpr, D: tl.constexpr,
               QH_STRIDE: tl.constexpr, QD_STRIDE: tl.constexpr, KH_STRIDE: tl.constexpr,
               KD_STRIDE: tl.constexpr, CD_STRIDE: tl.constexpr, SD_STRIDE: tl.constexpr,
               TILE: tl.constexpr):
    lane = tl.program_id(0).to(tl.int64) * TILE + tl.arange(0, TILE)
    head, dim = lane // D, lane % D
    half: tl.constexpr = D // 2
    paired = (dim + half) % D
    query = head < QH
    key = (head >= QH) & (head < QH + KH)
    xq = tl.load(q + head * QH_STRIDE + dim * QD_STRIDE, query, 0).to(tl.float32)
    rq = tl.load(q + head * QH_STRIDE + paired * QD_STRIDE, query, 0).to(tl.float32)
    xk = tl.load(k + (head - QH) * KH_STRIDE + dim * KD_STRIDE, key, 0).to(tl.float32)
    rk = tl.load(k + (head - QH) * KH_STRIDE + paired * KD_STRIDE, key, 0).to(tl.float32)
    x = tl.where(query, xq, xk)
    rotated = tl.where(query, rq, rk)
    rotated = tl.where(dim < half, -rotated, rotated)
    c = tl.load(cos + dim * CD_STRIDE).to(tl.float32)
    s = tl.load(sin + dim * SD_STRIDE).to(tl.float32)
    # Match the two BF16-rounded products followed by a BF16-rounded sum.
    a = (x * c).to(tl.bfloat16).to(tl.float32)
    b = (rotated * s).to(tl.bfloat16).to(tl.float32)
    tl.store(out + lane, a + b, head < QH + KH)


def rotary_single(q, k, cos, sin):
    """Return rotated Q and K for one CUDA BF16 token with even head width."""
    if not q.is_cuda or q.ndim != 4 or k.ndim != 4 or q.shape[0] != 1 or q.shape[2] != 1:
        raise ValueError("Expected batch-one, single-token CUDA attention inputs")
    qh, kh, width = q.shape[1], k.shape[1], q.shape[-1]
    if not qh or not kh or width < 2 or width % 2 or k.shape != (1, kh, 1, width):
        raise ValueError("Expected nonempty Q/K head counts and matching even head widths")
    if cos.shape != (1, 1, width) or sin.shape != cos.shape:
        raise ValueError("Expected one rotary coefficient per head channel")
    if any(t.device != q.device or t.dtype != torch.bfloat16 for t in (q, k, cos, sin)):
        raise ValueError("Expected BF16 Q, K and coefficients on the same CUDA device")
    out = torch.empty((qh + kh, width), device=q.device, dtype=q.dtype)
    with torch.cuda.device(q.device):
        _rotate_qk[(triton.cdiv((qh + kh) * width, 128),)](
            q, k, cos, sin, out, qh, kh, width, q.stride(1), q.stride(3), k.stride(1), k.stride(3),
            cos.stride(-1), sin.stride(-1), 128, num_warps=4, enable_fp_fusion=False,
        )
    return out[:qh].view(q.shape), out[qh:].view(k.shape)
