"""Prepared FP16 CSR residual addition for a semi-structured matrix product."""

import torch
import triton
import triton.language as tl


@triton.jit
def _add_residual(offsets, columns, values, x, out, N: tl.constexpr,
                  X0: tl.constexpr, X1: tl.constexpr, O0: tl.constexpr,
                  O1: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr,
                  PACKED: tl.constexpr, NARROW: tl.constexpr):
    row = tl.program_id(0)
    channels = tl.program_id(1) * BN + tl.arange(0, BN)
    offset_dtype: tl.constexpr = tl.int32 if NARROW else tl.int64
    channel_ids = channels.to(offset_dtype)
    start = tl.load(offsets + row).to(tl.int64)
    stop = tl.load(offsets + row + 1).to(tl.int64)
    lane = tl.arange(0, BK)
    accum = tl.zeros((BK, BN), tl.float32)
    for first in range(start, stop, BK):
        entries = first + lane
        valid = entries < stop
        if PACKED:
            word = tl.load(columns + entries, valid, 0).to(tl.uint32)
            cols = (word & 0xFFFF).to(tl.int32)
            weights = (word >> 16).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        else:
            cols = tl.load(columns + entries, valid, 0).to(tl.int32)
            weights = tl.load(values + entries, valid, 0).to(tl.float32)
        if NARROW:
            rhs_address = x + (cols[:, None] * X0 + channel_ids[None, :] * X1)
        else:
            rhs_address = x + cols[:, None].to(tl.int64) * X0 + channel_ids[None, :] * X1
        rhs = tl.load(rhs_address,
                      valid[:, None] & (channels[None, :] < N), 0).to(tl.float32)
        accum += weights[:, None] * rhs
    if NARROW:
        address = out + (row * O0 + channel_ids * O1)
    else:
        address = out + row.to(tl.int64) * O0 + channel_ids * O1
    base = tl.load(address, channels < N, 0).to(tl.float32)
    tl.store(address, base + tl.sum(accum, axis=0), channels < N)


def _fits_narrow_offsets(tensor, padded_channels):
    row_stride, channel_stride = tensor.stride()
    limit = torch.iinfo(torch.int32).max
    last = max(0, tensor.shape[0] - 1) * row_stride + (padded_channels - 1) * channel_stride
    return (padded_channels <= limit + 1 and 0 <= row_stride <= limit
            and 0 <= channel_stride <= limit and last <= limit)


class PreparedResidual:
    """Own a static, invariant-checked CUDA CSR residual for inference."""

    def __init__(self, csr, *, compact=True, packed=False):
        if (csr.layout != torch.sparse_csr or csr.ndim != 2 or not csr.is_cuda
                or csr.dtype != torch.float16 or csr.shape[1] > 65536
                or csr._nnz() > torch.iinfo(torch.int32).max):
            raise ValueError("Expected CUDA FP16 CSR with at most 65536 columns and int32-sized nnz")
        if packed and not compact:
            raise ValueError("Packed entries require compact column indices")
        self.shape = csr.shape
        self.offsets = csr.crow_indices().to(torch.int32).contiguous()
        self.values = csr.values().contiguous()
        if packed:
            weight_bits = self.values.view(torch.int16).to(torch.int32)
            self.columns = (weight_bits << 16) | csr.col_indices().to(torch.int32)
            self.values = None
        else:
            self.columns = csr.col_indices().to(torch.uint16 if compact else torch.int32).contiguous()

    @property
    def nbytes(self):
        return self.offsets.nbytes + self.columns.nbytes + (0 if self.values is None else self.values.nbytes)

    def _add_to_fresh_output(self, x, out, *, tile=(16, 32, 4), narrow=False):
        """Update a fresh FP16 product with no internal overlap or aliases."""
        if (x.ndim != 2 or x.shape[0] != self.shape[1] or out.shape != (self.shape[0], x.shape[1])
                or any(t.dtype != torch.float16 or t.device != self.offsets.device for t in (x, out))
                or x.requires_grad or out.requires_grad):
            raise ValueError("Expected compatible same-device FP16 inference operands")
        if out.numel():
            bk, max_bn, warps = tile
            if (bk not in (8, 16, 32, 64) or max_bn not in (8, 16, 32, 64, 128)
                    or warps not in (1, 2, 4, 8)):
                raise ValueError("Unsupported residual tile")
            bn = min(max_bn, triton.next_power_of_2(x.shape[1]))
            padded_channels = triton.cdiv(x.shape[1], bn) * bn
            narrow = (narrow and _fits_narrow_offsets(x, padded_channels)
                      and _fits_narrow_offsets(out, padded_channels))
            with torch.cuda.device(x.device):
                _add_residual[(self.shape[0], triton.cdiv(x.shape[1], bn))](
                    self.offsets, self.columns, self.values, x, out, x.shape[1],
                    *x.stride(), *out.stride(), bk, bn, self.values is None, narrow, num_warps=warps,
                )
        return out
