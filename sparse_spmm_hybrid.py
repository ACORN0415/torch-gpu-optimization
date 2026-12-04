"""Experimental Tensor Core tiles for locally overlapping CSR rows."""

from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from sparse_spmm import _compute_spmm_tile


class SpMMTiles(NamedTuple):
    bases: torch.Tensor
    neighbors: torch.Tensor
    mapping: torch.Tensor
    residual: torch.Tensor

    def to(self, device):
        return SpMMTiles(*(tensor.to(device) for tensor in self))


def make_spmm_tiles(offsets, columns, *, minimum=0.25):
    """Prepare fixed consecutive 16-row windows with at most 64 neighbors."""
    if (offsets.device.type != "cpu" or columns.device.type != "cpu"
            or offsets.dtype != torch.int32 or columns.dtype != torch.int32
            or offsets.ndim != 1 or columns.ndim != 1 or not offsets.numel()
            or not 0 < minimum <= 1):
        raise ValueError("Expected CPU CSR arrays and an occupancy threshold")
    bounds, cols = offsets.numpy(), columns.numpy()
    if bounds[0] != 0 or bounds[-1] != len(cols) or np.any(np.diff(bounds) < 0) or np.any(cols < 0):
        raise ValueError("Invalid CSR indices")
    bases, neighbors, maps, residual = [], [], [], []
    rows = len(bounds) - 1
    for first in range(0, rows, 16):
        stop = min(first + 16, rows)
        start_edge, end_edge = bounds[first], bounds[stop]
        # A full tile is only eligible when the arithmetic occupancy justifies it.
        if end_edge - start_edge >= minimum * 16 * 64:
            lengths = np.diff(bounds[first:stop + 1])
            local_rows = np.repeat(np.arange(stop - first), lengths)
            tile_cols = cols[start_edge:end_edge]
            unique, inverse = np.unique(tile_cols, return_inverse=True)
            if len(unique) <= 64:
                if np.any((local_rows[1:] == local_rows[:-1]) & (tile_cols[1:] <= tile_cols[:-1])):
                    raise ValueError("Tiled rows require sorted distinct columns")
                mapping = np.full((16, 64), -1, dtype=np.int32)
                mapping[local_rows, inverse] = np.arange(start_edge, end_edge, dtype=np.int32)
                neighbor = np.full(64, -1, dtype=np.int32)
                neighbor[:len(unique)] = unique
                bases.append(first)
                neighbors.append(neighbor)
                maps.append(mapping)
                continue
        residual.extend(range(first, stop))
    return SpMMTiles(torch.tensor(bases, dtype=torch.int32),
                     torch.from_numpy(np.asarray(neighbors, dtype=np.int32).reshape(-1, 64)),
                     torch.from_numpy(np.asarray(maps, dtype=np.int32).reshape(-1, 16, 64)),
                     torch.tensor(residual, dtype=torch.int32))


@triton.jit
def _hybrid_spmm(offsets, cols, values, dense, out, bases, neighbors, mapping,
                  residual, tile_count, M: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0)
    if pid < tile_count:
        dense_tile = pid.to(tl.int64)
        row = tl.arange(0, 16)
        k = tl.arange(0, 64)
        n = tl.program_id(1) * 64 + tl.arange(0, 64)
        first = tl.load(bases + dense_tile).to(tl.int64)
        edge = tl.load(mapping + dense_tile * 1024 + row[:, None] * 64 + k[None, :])
        col = tl.load(neighbors + dense_tile * 64 + k).to(tl.int64)
        a = tl.load(values + edge, edge >= 0, 0)
        b = tl.load(dense + col[:, None] * N + n[None, :],
                    (col[:, None] >= 0) & (n[None, :] < N), 0)
        result = tl.dot(a, b)
        tl.store(out + (first + row[:, None]) * N + n[None, :], result,
                 (first + row[:, None] < M) & (n[None, :] < N))
    else:
        tile = (pid - tile_count) * tl.cdiv(N, 64) + tl.program_id(1)
        _compute_spmm_tile(tile, offsets, cols, values, dense, out, None, residual, N,
                           N, 64, 8, 0, True)


def hybrid_spmm(offsets, columns, values, dense, plan):
    """Multiply finite low-precision operands with FP32 output.

    Supply the unmodified plan prepared from these CSR indices. Columns
    must be within the dense operand, and values follow CSR order.
    """
    if (dense.ndim != 2 or values.shape != columns.shape or columns.ndim != 1
            or offsets.ndim != 1 or not offsets.numel() or not dense.is_cuda
            or offsets.dtype != torch.int32 or columns.dtype != torch.int32
            or dense.dtype not in (torch.float16, torch.bfloat16) or values.dtype != dense.dtype
            or any(t.device != dense.device or not t.is_contiguous() for t in (offsets, columns, values, dense, *plan))
            or any(t.dtype != torch.int32 for t in plan)):
        raise ValueError("Expected contiguous CUDA CSR inputs, low-precision operands and a matching plan")
    rows, width = offsets.numel() - 1, dense.shape[1]
    windows = plan.bases.numel()
    if (plan.bases.ndim != 1 or plan.residual.ndim != 1
            or plan.neighbors.shape != (windows, 64) or plan.mapping.shape != (windows, 16, 64)
            or triton.cdiv(width, 64) > 65535):
        raise ValueError("Invalid row tile plan or output width")
    result = torch.empty((rows, width), dtype=torch.float32, device=dense.device)
    if result.numel():
        with torch.cuda.device(dense.device):
            _hybrid_spmm[(plan.bases.numel() + plan.residual.numel(), triton.cdiv(width, 64))](
                offsets, columns, values, dense, result, *plan, plan.bases.numel(), rows, width,
                num_warps=4,
            )
    return result
