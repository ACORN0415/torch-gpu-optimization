"""FP32 CSR sampling without materializing gathered feature matrices."""

import torch
import triton
import triton.language as tl


@triton.jit
def _sampled_dot(a, b, rows, cols, out, nnz, K: tl.constexpr, E: tl.constexpr, F: tl.constexpr, destinations=None):
    edge = tl.program_id(0).to(tl.int64) * E + tl.arange(0, E)
    feature = tl.arange(0, F)
    row = tl.load(rows + edge, edge < nnz, 0).to(tl.int64)
    col = tl.load(cols + edge, edge < nnz, 0).to(tl.int64)
    valid = (edge[:, None] < nnz) & (feature[None, :] < K)
    x = tl.load(a + row[:, None] * K + feature[None, :], valid, 0).to(tl.float32)
    y = tl.load(b + col[:, None] * K + feature[None, :], valid, 0).to(tl.float32)
    dst = edge if destinations is None else tl.load(destinations + edge, edge < nnz, 0).to(tl.int64)
    tl.store(out + dst, tl.sum(x * y, axis=1), edge < nnz)


@triton.jit
def _sampled_dot_csr(a, b, offsets, cols, out, plan, K: tl.constexpr, E: tl.constexpr,
                     F: tl.constexpr, TILED: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    if TILED:
        row = tl.load(plan + pid * 2).to(tl.int64)
        start = tl.load(plan + pid * 2 + 1).to(tl.int64)
        if start == -1:
            start = tl.load(offsets + row).to(tl.int64)
        stop = tl.minimum(tl.load(offsets + row + 1).to(tl.int64), start + E)
    else:
        row = pid
        start = tl.load(offsets + row).to(tl.int64)
        stop = tl.load(offsets + row + 1).to(tl.int64)
    if start < stop:
        feature = tl.arange(0, F)
        x = tl.load(a + row * K + feature, feature < K, 0).to(tl.float32)
        for base in range(start, stop, E):
            edge = base + tl.arange(0, E)
            col = tl.load(cols + edge, edge < stop, 0).to(tl.int64)
            valid = (edge[:, None] < stop) & (feature[None, :] < K)
            y = tl.load(b + col[:, None] * K + feature[None, :], valid, 0).to(tl.float32)
            tl.store(out + edge, tl.sum(x[None, :] * y, axis=1), edge < stop)


def _validate(a, b, index, cols, *, low_precision=False):
    if (a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1]
            or not 1 <= a.shape[1] <= 1024):
        raise ValueError("Expected two matrices with a common feature width in [1, 1024]")
    if index.ndim != 1 or cols.ndim != 1:
        raise ValueError("Expected one-dimensional CSR indices")
    allowed = (torch.float32, torch.float16, torch.bfloat16) if low_precision else (torch.float32,)
    if a.dtype not in allowed or b.dtype != a.dtype:
        raise ValueError("Expected matching supported feature dtype")
    for tensor, dtype in ((a, a.dtype), (b, a.dtype),
                          (index, torch.int32), (cols, torch.int32)):
        if tensor.dtype != dtype or not tensor.is_cuda or tensor.device != a.device or not tensor.is_contiguous():
            raise ValueError("Expected contiguous features and int32 IDs on the same CUDA device")


def sampled_dot(a, b, rows, cols, *, edges_per_program=8, num_warps=4):
    """Return FP32 sampled dots for valid IDs and matching FP32, FP16 or BF16 features."""
    _validate(a, b, rows, cols, low_precision=True)
    if rows.shape != cols.shape:
        raise ValueError("Expected matching vectors of CSR row and column IDs")
    if (type(edges_per_program) is not int or edges_per_program not in (4, 8, 16, 32)
            or type(num_warps) is not int or num_warps not in (1, 2, 4)):
        raise ValueError("Expected a supported edge tile and warp count")
    out = torch.empty(rows.shape, device=a.device, dtype=torch.float32)
    if rows.numel():
        with torch.cuda.device(a.device):
            _sampled_dot[(triton.cdiv(rows.numel(), edges_per_program),)](
                a, b, rows, cols, out, rows.numel(), a.shape[1], edges_per_program,
                triton.next_power_of_2(a.shape[1]), num_warps=num_warps,
            )
    return out



def sampled_dot_csr(a, b, offsets, cols, *, plan=None, num_warps=4):
    """Compute FP32 sampled dots from valid CUDA CSR offsets and column IDs.

    Offsets start at zero, are nondecreasing, and end at cols.numel().
    Column IDs must index b. An optional plan must come from
    make_segment_plan for these offsets and a segment size of 16. Rebuild
    the plan when the offsets change.
    """
    _validate(a, b, offsets, cols, low_precision=True)
    if type(num_warps) is not int or num_warps not in (1, 2, 4):
        raise ValueError("Expected a supported warp count")
    if offsets.numel() != a.shape[0] + 1:
        raise ValueError("Expected one CSR offset per row plus a terminal offset")
    if plan is not None and (
        plan.ndim != 2 or plan.shape[1] != 2 or plan.dtype != torch.int32
        or plan.device != a.device or not plan.is_contiguous()
        or (cols.numel() > 0 and plan.shape[0] == 0)
    ):
        raise ValueError("Expected a contiguous CUDA int32 (row, start) tile plan")
    out = torch.empty(cols.shape, device=a.device, dtype=torch.float32)
    if cols.numel():
        with torch.cuda.device(a.device):
            programs = a.shape[0] if plan is None else plan.shape[0]
            _sampled_dot_csr[(programs,)](
                a, b, offsets, cols, out, plan, a.shape[1], 16, triton.next_power_of_2(a.shape[1]),
                plan is not None, num_warps=num_warps,
            )
    return out
