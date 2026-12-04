"""FP32 CSR sampling without materializing gathered feature matrices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sampled_dot(a, b, rows, cols, out, nnz, K: tl.constexpr, E: tl.constexpr, F: tl.constexpr):
    edge = tl.program_id(0).to(tl.int64) * E + tl.arange(0, E)
    feature = tl.arange(0, F)
    row = tl.load(rows + edge, edge < nnz, 0).to(tl.int64)
    col = tl.load(cols + edge, edge < nnz, 0).to(tl.int64)
    valid = (edge[:, None] < nnz) & (feature[None, :] < K)
    x = tl.load(a + row[:, None] * K + feature[None, :], valid, 0)
    y = tl.load(b + col[:, None] * K + feature[None, :], valid, 0)
    tl.store(out + edge, tl.sum(x * y, axis=1), edge < nnz)


def sampled_dot(a, b, rows, cols):
    """Return one value per supplied pair of valid, precomputed row and column IDs."""
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]
            or not 1 <= a.shape[1] <= 1024):
        raise ValueError("Expected two matrices with a common feature width in [1, 1024]")
    if rows.ndim != 1 or rows.shape != cols.shape:
        raise ValueError("Expected matching vectors of CSR row and column IDs")
    for tensor, dtype in ((a, torch.float32), (b, torch.float32),
                          (rows, torch.int32), (cols, torch.int32)):
        if tensor.dtype != dtype or not tensor.is_cuda or tensor.device != a.device or not tensor.is_contiguous():
            raise ValueError("Expected contiguous FP32 features and int32 IDs on the same CUDA device")
    out = torch.empty(rows.shape, device=a.device, dtype=a.dtype)
    if rows.numel():
        with torch.cuda.device(a.device):
            _sampled_dot[(triton.cdiv(rows.numel(), 8),)](
                a, b, rows, cols, out, rows.numel(), a.shape[1], 8, triton.next_power_of_2(a.shape[1])
            )
    return out
