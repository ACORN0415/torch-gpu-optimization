"""Deterministic, bounded CSR row decomposition for hybrid SpMM."""

from typing import NamedTuple

import numpy as np
import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.linear_splitk import _storage_alias
from torch_gpu_optimization.sparse.spmm.sparse_spmm import _spmm_epilogue, _sum_csr_spmm_range
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import KBucketedSpMM, PackedResidualSpMM, SpMMTiles, hybrid_spmm


class LongRowSpMMPlan(NamedTuple):
    remaining: torch.Tensor
    segments: torch.Tensor
    row_segments: torch.Tensor
    residual_rows: int
    longest_degree: int
    max_workspace_bytes: int

    def to(self, device):
        return self._replace(remaining=self.remaining.to(device), segments=self.segments.to(device),
                             row_segments=self.row_segments.to(device))

    def workspace_bytes(self, width):
        return self.segments.shape[0] * width * 4

    def uses_segments(self, width):
        return 0 < self.workspace_bytes(width) <= self.max_workspace_bytes


def _residual_tiles(plan):
    if isinstance(plan, PackedResidualSpMM):
        plan = plan.tiles
    if isinstance(plan, KBucketedSpMM):
        plan = plan.tiles
    if not isinstance(plan, SpMMTiles):
        raise ValueError("Expected a hybrid SpMM plan")
    return plan


def _replace_residual(plan, remaining):
    if isinstance(plan, (PackedResidualSpMM, KBucketedSpMM)):
        return plan._replace(tiles=_replace_residual(plan.tiles, remaining))
    return plan._replace(residual=remaining)


def make_long_row_spmm_plan(offsets, plan, *, min_degree=512, segment_size=128, max_segments=262144,
                           max_workspace_bytes=64 * 1024**2):
    """Choose long residual rows and divide their CSR entries into bounded chunks.

    Only residual rows with degree at least min_degree and twice segment_size
    are eligible. If the segment cap is exceeded, leave the original plan in use.
    The input plan may include K buckets and packed short residual rows.
    """
    tiles = _residual_tiles(plan)
    if (offsets.dtype != torch.int32 or offsets.device.type != "cpu" or offsets.ndim != 1
            or not offsets.numel() or tiles.residual.dtype != torch.int32
            or tiles.residual.ndim != 1 or tiles.residual.device.type != "cpu"):
        raise ValueError("Expected CPU int32 CSR offsets and a matching CPU hybrid plan")
    if (type(min_degree) is not int or min_degree < 1
            or type(segment_size) is not int or segment_size not in (32, 64, 128, 256)
            or type(max_segments) is not int or max_segments < 0
            or type(max_workspace_bytes) is not int or max_workspace_bytes < 0):
        raise ValueError("Invalid long-row thresholds or segment size")
    bounds = offsets.numpy()
    rows = tiles.residual.numpy()
    if (bounds[0] != 0 or np.any(bounds[1:] < bounds[:-1])
            or np.any(rows < 0) or np.any(rows >= len(bounds) - 1)):
        raise ValueError("Invalid CSR offsets or residual row IDs")

    degrees = bounds[rows + 1] - bounds[rows]
    longest_degree = int(degrees.max(initial=0))
    selected = degrees >= max(min_degree, 2 * segment_size)
    selected_rows = rows[selected]
    starts, ends = bounds[selected_rows], bounds[selected_rows + 1]
    counts = (ends.astype(np.int64) - starts + segment_size - 1) // segment_size
    splits = np.concatenate(([0], counts.cumsum()))
    total = int(splits[-1])
    if not total or total > min(max_segments, max_workspace_bytes // 4, np.iinfo(np.int32).max):
        empty = torch.empty((0, 2), dtype=torch.int32)
        return LongRowSpMMPlan(tiles.residual, empty, empty, len(rows), longest_degree, max_workspace_bytes)

    if isinstance(plan, PackedResidualSpMM) and np.any(selected[:plan.short_count]):
        raise ValueError("Packed short rows cannot be segmented")
    indices = np.arange(total) - np.repeat(splits[:-1], counts)
    entries = np.repeat(starts, counts) + indices * segment_size
    limits = np.minimum(entries + segment_size, np.repeat(ends, counts))
    segments = torch.from_numpy(np.column_stack((entries, limits)).astype(np.int32))
    row_segments = torch.from_numpy(np.column_stack((selected_rows, splits[:-1])).astype(np.int32))
    sentinel = torch.tensor([[-1, total]], dtype=torch.int32)
    return LongRowSpMMPlan(torch.from_numpy(rows[~selected]), segments, torch.cat((row_segments, sentinel)),
                           len(rows), longest_degree, max_workspace_bytes)


@triton.jit
def _long_row_partials(cols, values, dense, segments, partials, N: tl.constexpr,
                       DENSE_STRIDE: tl.constexpr, BLOCK_N: tl.constexpr):
    segment = tl.program_id(0).to(tl.int64)
    channels = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    start = tl.load(segments + segment * 2).to(tl.int64)
    end = tl.load(segments + segment * 2 + 1).to(tl.int64)
    result = _sum_csr_spmm_range(cols, values, dense, start, end, channels, DENSE_STRIDE, N, 8, BLOCK_N)
    tl.store(partials + segment * N + channels, result, channels < N)


@triton.jit
def _long_row_combine(partials, row_segments, out, bias, N: tl.constexpr,
                      OUT_STRIDE: tl.constexpr, BLOCK_N: tl.constexpr, RELU: tl.constexpr):
    descriptor = row_segments + tl.program_id(0).to(tl.int64) * 2
    row = tl.load(descriptor).to(tl.int64)
    start = tl.load(descriptor + 1).to(tl.int64)
    end = tl.load(descriptor + 3).to(tl.int64)
    channels = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    lane = tl.arange(0, 8)
    accum = tl.zeros((8, BLOCK_N), tl.float32)
    for block in range(start, end, 8):
        partition = block + lane
        accum += tl.load(partials + partition[:, None] * N + channels[None, :],
                         (partition[:, None] < end) & (channels[None, :] < N), 0.0)
    shift = tl.load(bias + channels, channels < N, 0.0) if bias is not None else None
    result = _spmm_epilogue(tl.sum(accum, axis=0), shift, RELU)
    tl.store(out + row * OUT_STRIDE + channels, result, channels < N)


def long_row_hybrid_spmm(offsets, columns, values, dense, plan, long_rows, *, num_warps=4,
                         residual_warps=None, segment_warps=2, block_n=64, small_tail=False,
                         output_alignment=1, bias=None, relu=False, output_dtype=torch.float32,
                         out=None, workspace=None):
    """Use the hybrid path for ordinary rows and a two-pass reduction for long rows.

    Pass an unmodified long-row plan built from the same CPU CSR offsets and
    matching hybrid plan. Weights can be prepared independently on the device.
    An optional reusable, contiguous FP32 workspace has shape (segments, N).
    The workspace is ignored if the scratch-byte limit disables decomposition.
    Long rows accumulate in FP32 and apply the bias, ReLU, and cast only on the
    final store. Grouping the sum by segment can change floating-point rounding.
    """
    if not isinstance(long_rows, LongRowSpMMPlan) or type(segment_warps) is not int or segment_warps not in (1, 2, 4):
        raise ValueError("Expected a long-row SpMM plan and one, two or four segment warps")
    opts = dict(num_warps=num_warps, residual_warps=residual_warps, block_n=block_n, small_tail=small_tail,
                output_alignment=output_alignment, bias=bias, relu=relu, output_dtype=output_dtype, out=out)
    if dense.ndim != 2 or not long_rows.uses_segments(dense.shape[1]):
        return hybrid_spmm(offsets, columns, values, dense, plan, **opts)

    tiles = _residual_tiles(plan)
    remaining, segments, row_segments = long_rows[:3]
    width = dense.shape[1]
    active_rows = row_segments.shape[0] - 1
    if (tiles.residual.numel() != long_rows.residual_rows or not 0 < active_rows <= segments.shape[0]
            or remaining.shape != (tiles.residual.numel() - active_rows,)
            or segments.shape != (segments.shape[0], 2) or row_segments.shape != (active_rows + 1, 2)
            or any(t.device != dense.device or t.dtype != torch.int32 or not t.is_contiguous()
                   for t in (remaining, segments, row_segments))):
        raise ValueError("Expected matching contiguous CUDA long-row plan metadata")
    workspace_shape = (segments.shape[0], width)
    metadata = (offsets, columns, values, dense, *tiles, remaining, segments, row_segments, bias)
    if out is not None and any(_storage_alias(out, t) for t in (tiles.residual, segments, row_segments)):
        raise ValueError("Output aliases long-row SpMM metadata")
    if workspace is None:
        workspace = dense.new_empty(workspace_shape, dtype=torch.float32)
    elif (workspace.shape != workspace_shape or workspace.dtype != torch.float32
          or workspace.device != dense.device or not workspace.is_contiguous() or workspace.requires_grad
          or any(t is not None and _storage_alias(workspace, t) for t in (*metadata, out))):
        raise ValueError("Expected a non-aliasing contiguous FP32 workspace for long-row SpMM")

    regular = _replace_residual(plan, remaining)
    if not (tiles.bases.numel() or remaining.numel() or tiles.empty_rows.numel()) and residual_warps is None:
        opts["residual_warps"] = 4  # No regular branch to launch.
    result = hybrid_spmm(offsets, columns, values, dense, regular, **opts)
    channel_blocks = triton.cdiv(width, block_n)
    with torch.cuda.device(dense.device):
        _long_row_partials[(segments.shape[0], channel_blocks)](
            columns, values, dense, segments, workspace, width, dense.stride(0), block_n, num_warps=segment_warps,
        )
        _long_row_combine[(active_rows, channel_blocks)](
            workspace, row_segments, result, bias, width, result.stride(0), block_n, relu, num_warps=segment_warps,
        )
    return result
