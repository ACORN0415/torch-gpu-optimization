"""Prepared FP16 CSR residual addition for a semi-structured matrix product."""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_residual(offsets, columns, values, x, out, N: tl.constexpr,
                  X0: tl.constexpr, X1: tl.constexpr, O0: tl.constexpr,
                  O1: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    channels = tl.program_id(1) * BN + tl.arange(0, BN)
    start = tl.load(offsets + row).to(tl.int64)
    stop = tl.load(offsets + row + 1).to(tl.int64)
    lane = tl.arange(0, BK)
    accum = tl.zeros((BK, BN), tl.float32)
    for first in range(start, stop, BK):
        entries = first + lane
        valid = entries < stop
        cols = tl.load(columns + entries, valid, 0).to(tl.int32)
        weights = tl.load(values + entries, valid, 0).to(tl.float32)
        rhs = tl.load(x + cols[:, None].to(tl.int64) * X0 + channels[None, :].to(tl.int64) * X1,
                      valid[:, None] & (channels[None, :] < N), 0).to(tl.float32)
        accum += weights[:, None] * rhs
    address = out + row.to(tl.int64) * O0 + channels.to(tl.int64) * O1
    base = tl.load(address, channels < N, 0).to(tl.float32)
    tl.store(address, base + tl.sum(accum, axis=0), channels < N)


class PreparedResidual:
    """Own a static, invariant-checked CUDA CSR residual for inference."""

    def __init__(self, csr, *, compact=True):
        if (csr.layout != torch.sparse_csr or csr.ndim != 2 or not csr.is_cuda
                or csr.dtype != torch.float16 or csr.shape[1] > 65536
                or csr._nnz() > torch.iinfo(torch.int32).max):
            raise ValueError("Expected CUDA FP16 CSR with at most 65536 columns and int32-sized nnz")
        self.shape = csr.shape
        self.offsets = csr.crow_indices().to(torch.int32).contiguous()
        self.columns = csr.col_indices().to(torch.uint16 if compact else torch.int32).contiguous()
        self.values = csr.values().contiguous()

    @property
    def nbytes(self):
        return self.offsets.nbytes + self.columns.nbytes + self.values.nbytes

    def _add_to_fresh_output(self, x, out, *, tile=(16, 32, 4)):
        """Update a fresh FP16 product with no internal overlap or aliases."""
        if (x.ndim != 2 or x.shape[0] != self.shape[1] or out.shape != (self.shape[0], x.shape[1])
                or any(t.dtype != torch.float16 or t.device != self.values.device for t in (x, out))
                or x.requires_grad or out.requires_grad):
            raise ValueError("Expected compatible same-device FP16 inference operands")
        if out.numel():
            bk, max_bn, warps = tile
            if (bk not in (8, 16, 32, 64) or max_bn not in (8, 16, 32, 64, 128)
                    or warps not in (1, 2, 4, 8)):
                raise ValueError("Unsupported residual tile")
            bn = min(max_bn, triton.next_power_of_2(x.shape[1]))
            with torch.cuda.device(x.device):
                _add_residual[(self.shape[0], triton.cdiv(x.shape[1], bn))](
                    self.offsets, self.columns, self.values, x, out, x.shape[1],
                    *x.stride(), *out.stride(), bk, bn, num_warps=warps,
                )
        return out
