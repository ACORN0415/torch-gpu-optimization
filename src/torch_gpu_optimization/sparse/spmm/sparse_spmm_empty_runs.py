"""Optional contiguous empty-row fill for fixed hybrid SpMM plans."""

from functools import partial
from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias
from torch_gpu_optimization.sparse.spmm.sparse_spmm import _fill_empty_run_tile
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (
    KBucketedSpMM, PackedResidualSpMM, SpMMTiles, bind_hybrid_spmm, hybrid_spmm,
)


class EmptyRunFillPlan(NamedTuple):
    scattered_rows: torch.Tensor
    bounds: torch.Tensor
    empty_rows: int
    run_rows: int
    run_count: int
    width: int
    block_elems: int

    def to(self, device):
        if not self.bounds.numel():
            return self
        return self._replace(scattered_rows=self.scattered_rows.to(device), bounds=self.bounds.to(device))


def _tiles(plan):
    if isinstance(plan, PackedResidualSpMM):
        plan = plan.tiles
    if isinstance(plan, KBucketedSpMM):
        plan = plan.tiles
    if not isinstance(plan, SpMMTiles):
        raise ValueError("Expected a hybrid SpMM plan")
    return plan


def _with_empty_rows(plan, rows):
    if isinstance(plan, (PackedResidualSpMM, KBucketedSpMM)):
        return plan._replace(tiles=_with_empty_rows(plan.tiles, rows))
    return plan._replace(empty_rows=rows)


def make_empty_run_fill_plan(offsets, plan, width, *, min_run_rows=8, block_elems=2048,
                             compact_bounds=False):
    """Build width-specific fill tiles for complete runs of empty output rows.

    Run discovery uses the existing plan's empty rows, which must have been
    grouped beforehand. Bounds use flattened output element offsets. Each
    tile is contained in one aligned block of block_elems elements. Use the
    original plan when the run metadata would exceed the removed row IDs.
    Compact bounds use int32 for outputs with an int32-sized element count
    and preserve the default tile partition.
    """
    empty = _tiles(plan).empty_rows
    if (offsets.ndim != 1 or offsets.dtype != torch.int32 or offsets.device.type != "cpu"
            or not offsets.numel() or empty.ndim != 1 or empty.dtype != torch.int32 or empty.device.type != "cpu"):
        raise ValueError("Expected CPU int32 CSR offsets and grouped empty-row IDs")
    if (type(width) is not int or width < 0 or type(min_run_rows) is not int or min_run_rows < 2
            or type(compact_bounds) is not bool
            or type(block_elems) is not int or block_elems not in (1024, 2048, 4096)
            or width * (offsets.numel() - 1) > np.iinfo(np.int64).max - block_elems):
        raise ValueError("Invalid width, empty-run size or fill tile size")

    rows = np.sort(empty.numpy().astype(np.int64))
    no_runs = EmptyRunFillPlan(empty, torch.empty((0, 2), dtype=torch.int64), len(rows), 0, 0, width, block_elems)
    if not len(rows):
        return no_runs
    if (rows[0] < 0 or rows[-1] + 1 >= offsets.numel() or np.any(rows[1:] == rows[:-1])
            or np.any(offsets.numpy()[rows] != offsets.numpy()[rows + 1])):
        raise ValueError("Expected unique IDs of empty CSR rows")
    if not width or len(rows) < min_run_rows:
        return no_runs

    splits = np.flatnonzero(np.diff(rows) != 1) + 1
    starts, ends = np.r_[0, splits], np.r_[splits, len(rows)]
    lengths = ends - starts
    select = lengths >= min_run_rows
    if not select.any():
        return no_runs

    left = rows[starts[select]] * width
    right = (rows[ends[select] - 1] + 1) * width
    begin_block = left // block_elems
    counts = (right - 1) // block_elems - begin_block + 1
    total = counts.sum()
    run_rows = int(lengths[select].sum())
    if total * 16 >= run_rows * 4:
        return no_runs

    task = np.arange(total) - np.repeat(counts.cumsum() - counts, counts)
    tile_base = (task + np.repeat(begin_block, counts)) * block_elems
    bounds = np.column_stack((np.maximum(tile_base, np.repeat(left, counts)),
                              np.minimum(tile_base + block_elems, np.repeat(right, counts))))
    if compact_bounds and width * (offsets.numel() - 1) <= np.iinfo(np.int32).max:
        bounds = bounds.astype(np.int32)
    scattered = rows[~np.repeat(select, lengths)].astype(np.int32)
    return EmptyRunFillPlan(torch.from_numpy(scattered), torch.from_numpy(bounds), len(rows),
                            run_rows, len(left), width, block_elems)


@triton.jit
def _fill_empty_runs(bounds, out, BLOCK: tl.constexpr, BOUNDARY_ALIGNMENT: tl.constexpr):
    _fill_empty_run_tile(tl.program_id(0), bounds, out, BLOCK, BOUNDARY_ALIGNMENT)


def bind_empty_run_hybrid_spmm(offsets, columns, values, dense, plan, empty_runs, *, num_warps=4, residual_warps=None,
                          block_n=64, small_tail=False, output_alignment=1, bias=None, relu=False,
                          output_dtype=torch.float32, out=None, work_order=None, fuse_run_fill=False,
                          prebind_launch=False):
    """Bind a reusable SpMM call for fixed buffers and an empty-run plan.

    The unchanged hybrid kernel handles active rows and scattered empty rows.
    Build both plans from the same CSR offsets and grouped hybrid plan.
    A combined launch can append the run tiles to its grid with fuse_run_fill.
    Pitched output, epilogues, custom work orders and width changes use the
    original hybrid plan. Keep buffer shapes and storage addresses fixed.
    Dense features may change in place. If the CSR values change, rebuild
    prepared weights, rebind the call and recapture any CUDA Graph that uses them.
    With prebind_launch, supply out and use the combined hybrid launch.
    This validates and binds its Triton arguments once. The callable uses the
    bound device's current stream. Synchronize reuse of out across streams.
    """
    if not isinstance(empty_runs, EmptyRunFillPlan) or type(fuse_run_fill) is not bool:
        raise ValueError("Expected an empty-run SpMM plan and a boolean fuse_run_fill flag")
    if (type(prebind_launch) is not bool
            or (prebind_launch and (not isinstance(out, torch.Tensor) or residual_warps is not None))):
        raise ValueError("Prebinding requires a combined launch with a preallocated output")
    options = dict(num_warps=num_warps, residual_warps=residual_warps, block_n=block_n, small_tail=small_tail,
                   output_alignment=output_alignment, bias=bias, relu=relu, output_dtype=output_dtype,
                   out=out, work_order=work_order)
    if prebind_launch:
        del options["residual_warps"]
    operands = offsets, columns, values, dense
    if (not empty_runs.bounds.numel() or dense.ndim != 2 or not dense.shape[1]
            or dense.shape[1] != empty_runs.width or bias is not None or relu is not False
            or work_order is not None or type(output_alignment) is not int
            or output_alignment not in (1, 16, 32) or dense.shape[1] % output_alignment
            or (out is not None and not out.is_contiguous())):
        if prebind_launch:
            return bind_hybrid_spmm(*operands, plan, **options)
        return lambda: hybrid_spmm(*operands, plan, **options)

    tiles = _tiles(plan)
    scattered, bounds = empty_runs[:2]
    if (empty_runs.empty_rows != tiles.empty_rows.numel()
            or scattered.shape != (empty_runs.empty_rows - empty_runs.run_rows,)
            or bounds.ndim != 2 or bounds.shape[1] != 2 or empty_runs.block_elems not in (1024, 2048, 4096)
            or scattered.dtype != torch.int32 or bounds.dtype not in (torch.int32, torch.int64)
            or any(t.device != dense.device or not t.is_contiguous() for t in (scattered, bounds))):
        raise ValueError("Expected matching contiguous CUDA empty-run plan metadata")
    if out is not None and any(_storage_alias(out, t) for t in (tiles.empty_rows, bounds)):
        raise ValueError("Output aliases empty-run SpMM metadata")

    hybrid_plan = _with_empty_rows(plan, scattered)
    regular_work = tiles.bases.numel() or tiles.residual.numel() or scattered.numel()
    bound_alignment = min(16, empty_runs.width & -empty_runs.width)
    if (fuse_run_fill and residual_warps is None and regular_work
            and type(block_n) is int and block_n in (16, 32, 64, 128)):
        channels = triton.cdiv(empty_runs.width, block_n)
        # Keep the existing x grid valid for exceptionally large plans.
        if (tiles.bases.numel() + tiles.residual.numel() + triton.cdiv(scattered.numel(), 16)
                + triton.cdiv(bounds.shape[0], channels) < (1 << 31)):
            options["_empty_run_fill"] = (bounds, empty_runs.block_elems, bound_alignment)
            if prebind_launch:
                return hybrid_spmm(*operands, hybrid_plan, _bind_launch=True, **options)
            return lambda: hybrid_spmm(*operands, hybrid_plan, **options)
    if prebind_launch:
        compute = bind_hybrid_spmm(*operands, hybrid_plan, **options)
        if not out.numel():
            return compute
        fill = partial(_fill_empty_runs[(bounds.shape[0],)], bounds, out, empty_runs.block_elems,
                       bound_alignment, num_warps=4)
        device = out.device

        def compute_and_fill_fixed():
            result = compute()
            with torch.cuda.device(device):
                fill()
            return result

        return compute_and_fill_fixed
    if not regular_work and residual_warps is None:
        options["residual_warps"] = 4  # The fill kernel owns the entire output.
    compute = partial(hybrid_spmm, *operands, hybrid_plan, **options)

    def compute_and_fill():
        result = compute()
        if result.numel():
            with torch.cuda.device(dense.device):
                _fill_empty_runs[(bounds.shape[0],)](
                    bounds, result, empty_runs.block_elems, bound_alignment, num_warps=4,
                )
        return result

    return compute_and_fill


def empty_run_hybrid_spmm(offsets, columns, values, dense, plan, empty_runs, **options):
    """Run SpMM once with contiguous output fill for eligible empty rows."""
    return bind_empty_run_hybrid_spmm(offsets, columns, values, dense, plan, empty_runs, **options)()
