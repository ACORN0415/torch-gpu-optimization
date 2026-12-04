"""Inference-only fused linear and GELU for contiguous CUDA FP16/BF16 matrices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _linear_gelu(a, w, bias, output, m, n, k,
                 bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr, tanh: tl.constexpr):
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    cols = tl.program_id(1) * bn + tl.arange(0, bn)
    inner = tl.arange(0, bk)
    acc = tl.full((bm, bn), 0, tl.float32)
    for block in range(tl.cdiv(k, bk)):
        depth = block * bk + inner
        x = tl.load(a + rows[:, None] * k + depth[None, :],
                    (rows[:, None] < m) & (depth[None, :] < k), other=0)
        weights = tl.load(w + cols[None, :] * k + depth[:, None],
                          (cols[None, :] < n) & (depth[:, None] < k), other=0)
        acc = tl.dot(x, weights, acc)
    offset = tl.load(bias + cols, cols < n, other=0).to(tl.float32)
    # Match the intermediate dtype of gelu(linear(...)) without writing it.
    x = (acc + offset[None, :]).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + rows[:, None] * n + cols[None, :], _gelu(x, tanh),
             (rows[:, None] < m) & (cols[None, :] < n))


@triton.jit
def _gelu(x, tanh: tl.constexpr):
    if tanh:
        z = 0.7978845608028654 * (x + 0.044715 * x * x * x)
        cdf = 1.0 / (1.0 + tl.exp(-2.0 * z))
    else:
        cdf = 0.5 * (1.0 + tl.erf(x * 0.7071067811865476))
    return x * cdf


@triton.jit
def _gemv_gelu(a, w, bias, output, n, k, bn: tl.constexpr, bk: tl.constexpr, tanh: tl.constexpr):
    cols = tl.program_id(0) * bn + tl.arange(0, bn)
    depth = tl.arange(0, bk)
    x = tl.load(a + depth, depth < k, other=0).to(tl.float32)
    weights = tl.load(w + cols[:, None] * k + depth[None, :],
                      (cols[:, None] < n) & (depth[None, :] < k), other=0).to(tl.float32)
    acc = tl.sum(weights * x[None, :], 1)
    offset = tl.load(bias + cols, cols < n, other=0).to(tl.float32)
    linear = (acc + offset).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + cols, _gelu(linear, tanh), cols < n)


def linear_gelu(a, weight, bias, *, approximate="none", tile_n=64, tile_k=32, gemv=False):
    """Apply linear then GELU, storing only the final output."""
    if (a.ndim != 2 or weight.ndim != 2 or bias.ndim != 1 or a.shape[1] != weight.shape[1]
            or bias.shape[0] != weight.shape[0] or not a.is_cuda
            or a.dtype not in (torch.float16, torch.bfloat16)
            or any(t.device != a.device or t.dtype != a.dtype or not t.is_contiguous()
                   for t in (a, weight, bias))):
        raise ValueError("Expected contiguous CUDA FP16/BF16 activation, weight, and bias tensors")
    if approximate not in ("none", "tanh") or tile_n not in (32, 64, 128) or tile_k not in (32, 64):
        raise ValueError("Unsupported GELU approximation or GEMM tile")
    m, k = a.shape
    n = weight.shape[0]
    if gemv and (m != 1 or k > 4096):
        raise ValueError("The GEMV variant expects one row and at most 4096 input columns")
    out = a.new_empty((m, n))
    if m and n:
        with torch.cuda.device(a.device):
            if gemv:
                _gemv_gelu[(triton.cdiv(n, 8),)](
                    a, weight, bias, out, n, k, 8, max(1, triton.next_power_of_2(k)),
                    approximate == "tanh", num_warps=4,
                )
                return out
            _linear_gelu[(triton.cdiv(m, 16), triton.cdiv(n, tile_n))](
                a, weight, bias, out, m, n, k, 16, tile_n, tile_k, approximate == "tanh", num_warps=4,
            )
    return out
