"""Static CTA ordering for the combined Tensor Core and CSR SpMM path."""

import math

import numpy as np
import torch

from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import KBucketedSpMM, PackedResidualSpMM, SpMMTiles, _spmm_tile_shapes_match


def make_spmm_work_order(offsets, plan, *, strategy="interleave", tensor_cost_scale=0.5):
    """Make a CPU int32 permutation for hybrid_spmm's combined launch.

    The first grid axis contains Tensor Core windows, packed residual blocks,
    remaining CSR rows, and fill blocks. Heavy-first sorts by a small static
    cost model. Interleave merges execution classes in proportion to their
    lengths, preserving the existing order within each class. Transfer the
    resulting permutation to CUDA once and reuse it with the matching plan.

    The model uses K for Tensor Core windows, CSR reduction loop length for
    ordinary residual rows, and padded capacity for packed/fill blocks.
    tensor_cost_scale weights Tensor Core work relative to CSR loop work.
    These costs rank work and are not calibrated runtimes.
    """
    if strategy not in ("heavy-first", "interleave"):
        raise ValueError("Expected heavy-first or interleave SpMM work order")
    if (type(tensor_cost_scale) not in (int, float)
            or not math.isfinite(tensor_cost_scale) or tensor_cost_scale <= 0):
        raise ValueError("Expected a finite positive Tensor Core cost scale")
    if (offsets.device.type != "cpu" or offsets.ndim != 1 or offsets.dtype != torch.int32
            or not offsets.numel()):
        raise ValueError("Expected CPU int32 CSR offsets")
    bounds = offsets.numpy().astype(np.int64)
    degrees = np.diff(bounds)
    if bounds[0] != 0 or np.any(degrees < 0):
        raise ValueError("Expected nondecreasing CSR offsets starting at zero")

    packed = plan if isinstance(plan, PackedResidualSpMM) else None
    plan = plan.tiles if packed is not None else plan
    buckets = plan if isinstance(plan, KBucketedSpMM) else None
    tiles = plan.tiles if buckets is not None else plan
    if (not isinstance(tiles, SpMMTiles) or any(t.device.type != "cpu" for t in tiles)
            or tiles.bases.ndim != 1 or tiles.residual.ndim != 1 or tiles.empty_rows.ndim != 1
            or tiles.residual.dtype != torch.int32 or not _spmm_tile_shapes_match(tiles, buckets)):
        raise ValueError("Expected a matching CPU hybrid SpMM plan")

    residual = tiles.residual.numpy()
    if np.any(residual < 0) or np.any(residual >= len(degrees)):
        raise ValueError("Residual rows must index the CSR offsets")
    pack_count, pack_cost, short_count = 0, 0, 0
    if packed is not None:
        _, short_count, max_short, rows_per_cta, nnz = packed
        if not 0 <= short_count <= len(residual) or nnz != bounds[-1] or (
            max_short not in (2, 4, 8, 16) or rows_per_cta not in (2, 4, 8)
        ):
            raise ValueError("Expected a packed residual plan matching the CSR offsets")
        pack_count = (short_count + rows_per_cta - 1) // rows_per_cta
        pack_cost = max_short * rows_per_cta

    windows = len(tiles.bases)
    count16, count32 = (buckets.count16, buckets.count32) if buckets is not None else (0, 0)
    tc_k = np.repeat((16, 32, 64), (count16, count32, windows - count16 - count32))
    # The residual branch uses K=8 loop steps. Count at least one unit for row
    # setup and output, including empty rows still routed through that branch.
    long_cost = np.maximum(8, ((degrees[residual[short_count:]] + 7) // 8) * 8)
    fill_count = (tiles.empty_rows.numel() + 15) // 16
    cost = np.concatenate((tc_k * tensor_cost_scale, np.full(pack_count, pack_cost),
                           long_cost, np.full(fill_count, 8)))
    if len(cost) > np.iinfo(np.int32).max:
        raise ValueError("SpMM work order exceeds int32 range")

    if strategy == "heavy-first":
        order = np.argsort(-cost, kind="stable")
    else:
        # Group Tensor Core widths, packed rows, power-of-two CSR degree bins,
        # and fills independently so each class retains its input locality.
        csr_bin = np.searchsorted(1 << np.arange(3, 32, dtype=np.int64), long_cost)
        classes = np.concatenate((np.repeat((0, 1, 2), (count16, count32, windows - count16 - count32)),
                                  np.full(pack_count, 3), 4 + csr_bin, np.full(fill_count, 33)))
        phase = np.empty(len(cost), dtype=np.float64)
        for label in np.unique(classes):
            ids = np.flatnonzero(classes == label)
            phase[ids] = (np.arange(len(ids)) + 0.5) / len(ids)
        order = np.lexsort((-cost, phase))
    return torch.from_numpy(order.astype(np.int32))
