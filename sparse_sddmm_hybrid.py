"""Density-based Tensor Core and SIMT dispatch for static CSR sampled dots."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from sparse_sddmm import _sampled_dot


class TilePlan(NamedTuple):
    shape: tuple
    nnz: int
    blocks: torch.Tensor
    mapping: torch.Tensor
    tail_rows: torch.Tensor
    tail_cols: torch.Tensor
    destinations: torch.Tensor

    def to(self, device):
        return TilePlan(self.shape, self.nnz, *(tensor.to(device) for tensor in self[2:]))

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self[2:])


def make_hybrid_plan(offsets, cols, shape, *, minimum=128):
    """Partition a valid CPU CSR pattern into dense 16×16 tiles and sampled edges."""
    m, n = shape
    if (min(m, n) < 0 or not 1 <= minimum <= 256 or offsets.shape != (m + 1,)
            or cols.ndim != 1 or offsets.device.type != "cpu" or cols.device.type != "cpu"
            or offsets.dtype != torch.int32 or cols.dtype != torch.int32):
        raise ValueError("Expected CPU CSR int32 indices, dimensions and a tile threshold")
    bounds, indices = offsets.tolist(), cols.tolist()
    if bounds[0] != 0 or bounds[-1] != len(indices) or any(b < a for a, b in zip(bounds, bounds[1:])):
        raise ValueError("Invalid CSR offsets")
    groups = {}
    for row, (lo, hi) in enumerate(zip(bounds, bounds[1:])):
        previous = -1
        for dest in range(lo, hi):
            col = indices[dest]
            if not previous < col < n:
                raise ValueError("CSR columns must be sorted and distinct within each row")
            previous = col
            block = row // 16, col // 16
            groups.setdefault(block, []).append((row, col, dest))
    if not any(len(edges) >= minimum for edges in groups.values()):
        empty = torch.empty(0, dtype=torch.int32)
        rows = torch.arange(m, dtype=torch.int32).repeat_interleave(offsets.diff())
        return TilePlan((m, n), len(indices), empty.view(0, 2), empty.view(0, 256),
                        rows, cols.clone(memory_format=torch.contiguous_format), empty)
    blocks, maps, rows, columns, dests = [], [], [], [], []
    for block, edges in groups.items():
        if len(edges) >= minimum:
            mapping = [-1] * 256
            for r, c, dest in edges:
                mapping[(r % 16) * 16 + c % 16] = dest
            blocks.append(block)
            maps.append(mapping)
        else:
            for r, c, dest in edges:
                rows.append(r)
                columns.append(c)
                dests.append(dest)
    def ints(items):
        return torch.tensor(items, dtype=torch.int32)
    return TilePlan((m, n), len(indices), ints(blocks).reshape(-1, 2), ints(maps).reshape(-1, 256),
                    ints(rows), ints(columns), ints(dests))


@triton.jit
def _tile_sddmm(a, b, blocks, mapping, out, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    row = tl.load(blocks + 2 * tile).to(tl.int64) * 16 + tl.arange(0, 16)
    col = tl.load(blocks + 2 * tile + 1).to(tl.int64) * 16 + tl.arange(0, 16)
    feature = tl.arange(0, 32)
    acc = tl.zeros((16, 16), tl.float32)
    for block in range(tl.cdiv(K, 32)):
        k = block * 32 + feature
        x = tl.load(a + row[:, None] * K + k[None, :],
                    (row[:, None] < M) & (k[None, :] < K), 0)
        y = tl.load(b + col[:, None] * K + k[None, :],
                    (col[:, None] < N) & (k[None, :] < K), 0)
        acc = tl.dot(x, tl.trans(y), acc)
    axis = tl.arange(0, 16)
    dest = tl.load(mapping + tile * 256 + axis[:, None] * 16 + axis[None, :])
    tl.store(out + dest, acc, dest >= 0)


def sampled_dot_hybrid(a, b, plan):
    """Sample FP16/BF16 features to FP32 values in the original CSR order.

    Supply a plan from make_hybrid_plan whose index tensors have not been
    modified. Its mask structure is fixed for the lifetime of the plan.
    """
    if (a.ndim != 2 or b.ndim != 2 or (a.shape[0], b.shape[0]) != plan.shape
            or a.shape[1] != b.shape[1] or not 1 <= a.shape[1] <= 1024
            or not a.is_cuda or b.device != a.device or b.dtype != a.dtype
            or a.dtype not in (torch.float16, torch.bfloat16)
            or not a.is_contiguous() or not b.is_contiguous()
            or any(t.device != a.device or t.dtype != torch.int32 or not t.is_contiguous() for t in plan[2:])):
        raise ValueError("Expected matching CUDA FP16/BF16 features and a CUDA int32 tile plan")
    out = torch.empty(plan.nnz, dtype=torch.float32, device=a.device)
    k = a.shape[1]
    with torch.cuda.device(a.device):
        if plan.blocks.shape[0]:
            _tile_sddmm[(plan.blocks.shape[0],)](a, b, plan.blocks, plan.mapping, out, *plan.shape, k)
        nnz_tail = plan.tail_rows.numel()
        if nnz_tail:
            _sampled_dot[(triton.cdiv(nnz_tail, 8),)](
                a, b, plan.tail_rows, plan.tail_cols, out, nnz_tail, k, 8, triton.next_power_of_2(k),
                plan.destinations if plan.destinations.numel() else None,
            )
    return out
