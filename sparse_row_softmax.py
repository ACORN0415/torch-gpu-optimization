"""CSR row probabilities with optional fused sampled dot products."""

from ctypes import c_float
import math

import torch
import triton
import triton.language as tl

from sparse_sddmm import _validate, sampled_dot_csr


@triton.jit
def _row_probabilities(a, b, logits, offsets, cols, out, E: tl.constexpr, K: tl.constexpr,
                       F: tl.constexpr, SCALE: tl.constexpr, FUSED: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    first = tl.load(offsets + row).to(tl.int64)
    stop = tl.load(offsets + row + 1).to(tl.int64)
    if first < stop:
        edge = first + tl.arange(0, E)
        valid = edge < stop
        if FUSED:
            feature = tl.arange(0, F)
            col = tl.load(cols + edge, valid, 0).to(tl.int64)
            x = tl.load(a + row * K + feature, feature < K, 0).to(tl.float32)
            y = tl.load(b + col[:, None] * K + feature[None, :],
                        valid[:, None] & (feature[None, :] < K), 0).to(tl.float32)
            score = tl.sum(x[None, :] * y, axis=1)
        else:
            score = tl.load(logits + edge, valid, 0)
        score = tl.where(valid, score * SCALE, -float("inf"))
        weights = tl.exp(score - tl.max(score, axis=0))
        tl.store(out + edge, weights / tl.sum(weights, axis=0), valid)


def _row_tile(max_degree, nnz):
    if (type(max_degree) is not int or not 0 <= max_degree <= 1024
            or (nnz and not max_degree)):
        raise ValueError("Expected a valid static maximum CSR row degree up to 1024")
    return triton.next_power_of_2(max(1, max_degree))


def csr_row_softmax(logits, offsets, max_degree, *, scale=1.0):
    """Return FP32 probabilities using valid CSR offsets and a static degree bound.

    Offsets must start at zero and end at logits.numel(). The supplied bound
    must be at least as large as the degree of every row.
    """
    if (logits.ndim != 1 or not logits.is_cuda or logits.dtype != torch.float32 or not logits.is_contiguous()
            or offsets.ndim != 1 or not offsets.numel() or offsets.device != logits.device
            or offsets.dtype != torch.int32 or not offsets.is_contiguous()):
        raise ValueError("Expected CUDA FP32 logits and contiguous CSR offsets")
    scale = c_float(scale).value
    if not math.isfinite(scale):
        raise ValueError("Expected a finite FP32 softmax scale")
    tile = _row_tile(max_degree, logits.numel())
    out = torch.empty_like(logits)
    if logits.numel():
        with torch.cuda.device(logits.device):
            _row_probabilities[(offsets.numel() - 1,)](
                None, None, logits, offsets, None, out, tile, 1, 1, scale, False,
            )
    return out


def sampled_csr_softmax(a, b, offsets, cols, max_degree):
    """Return scaled sampled-dot softmax in original CSR edge order.

    Offsets and columns must form a valid CSR mask, and max_degree must
    bound every row. Feature width times padded degree is limited to 32768.
    """
    _validate(a, b, offsets, cols, low_precision=True)
    if offsets.numel() != a.shape[0] + 1:
        raise ValueError("Expected one CSR offset per query plus a terminal offset")
    tile = _row_tile(max_degree, cols.numel())
    features = triton.next_power_of_2(a.shape[1])
    scale = a.shape[1]**-0.5
    if tile * features > 32768:
        return csr_row_softmax(sampled_dot_csr(a, b, offsets, cols), offsets, max_degree, scale=scale)
    out = torch.empty(cols.shape, dtype=torch.float32, device=a.device)
    if cols.numel():
        with torch.cuda.device(a.device):
            _row_probabilities[(a.shape[0],)](
                a, b, None, offsets, cols, out, tile, a.shape[1], features,
                scale, True, num_warps=4,
            )
    return out
