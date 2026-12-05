"""Opt-in, bounded CPU planning for panel-column hybrid SDDMM."""

from typing import NamedTuple

import numpy as np
from scipy import sparse
import torch


_BAND_ROWS = 64
_PANEL_ROWS = 16
_COARSE_WIDTH = 8
_SIMT_EDGE_WEIGHT = 4


class AdaptiveSDDMMOrder(NamedTuple):
    row_order: torch.Tensor
    baseline_bands: int
    exact_bands: int
    coarse_bands: int
    baseline_proxy: int
    selected_proxy: int


def _panel_proxy(columns, order, minimum):
    tiles, residual = 0, 0
    for start in range(0, len(order), _PANEL_ROWS):
        keys = np.concatenate([columns[row] for row in order[start:start + _PANEL_ROWS]])
        if not len(keys):
            continue
        _, frequency = np.unique(keys, return_counts=True)
        frequency.sort()
        blocks = np.add.reduceat(frequency[::-1], np.arange(0, len(frequency), _PANEL_ROWS))
        dense = blocks >= minimum
        tiles += int(dense.sum())
        residual += int(blocks[~dense].sum())
    return _PANEL_ROWS**2 * tiles + _SIMT_EDGE_WEIGHT * residual


def _cluster_band(columns, degrees, signatures):
    edges = np.concatenate(columns) // signatures
    unique, compact = np.unique(edges, return_inverse=True)
    bounds = np.r_[0, degrees.cumsum()]
    matrix = sparse.csr_matrix((np.ones(len(compact), dtype=np.int32), compact, bounds),
                               shape=(len(columns), len(unique)))
    matrix.sum_duplicates()
    matrix.data[:] = 1
    intersection = (matrix @ matrix.T).toarray()
    widths = np.diff(matrix.indptr)
    union = widths[:, None] + widths[None, :] - intersection
    similarity = np.divide(intersection, union, where=union > 0, out=np.zeros_like(intersection, dtype=np.float64))
    np.fill_diagonal(similarity, 0)

    alive = np.ones(len(columns), dtype=bool)
    order = np.empty(len(columns), dtype=np.int32)
    for start in range(0, len(order), _PANEL_ROWS):
        scores = np.zeros(len(columns), dtype=np.float64)
        stop = min(start + _PANEL_ROWS, len(order))
        for position in range(start, stop):
            source = degrees if position == start else scores
            row = int(np.argmax(np.where(alive, source, -1)))
            order[position] = row
            alive[row] = False
            scores += similarity[row]
    return order


def make_adaptive_sddmm_row_order(offsets, cols, shape, *, minimum=64, initial_order=None):
    """Choose 16-row panels within independent 64-row bands.

    Each band tries its input order and two greedy Jaccard clusterings,
    using exact column IDs or groups of eight columns. Select only using
    the fixed proxy of 256 per eligible Tensor Core tile and four per
    residual edge, evaluated with the actual panel-column packing rule.
    Equal scores keep the earlier candidate, starting with the input order.
    The returned CPU int32 permutation maps new positions to original row
    IDs. Pass it to make_hybrid_plan with panel_columns=True and the same
    minimum to preserve the original CSR output order.
    """
    rows, width = shape
    if (type(minimum) is not int or not 1 <= minimum <= 256
            or min(rows, width) < 0 or max(rows, width) > np.iinfo(np.int32).max
            or offsets.shape != (rows + 1,) or cols.ndim != 1
            or any(t.dtype != torch.int32 or t.device.type != "cpu" for t in (offsets, cols))):
        raise ValueError("Expected CPU int32 CSR arrays and a supported tile threshold")
    bounds, indices = offsets.resolve_neg().numpy(), cols.resolve_neg().numpy()
    if (bounds[0] != 0 or bounds[-1] != len(indices) or np.any(bounds[1:] < bounds[:-1])
            or np.any(indices < 0) or np.any(indices >= width)):
        raise ValueError("Invalid CSR shape or indices")
    inversions = indices[1:] <= indices[:-1]
    cuts = bounds[(bounds > 0) & (bounds < len(indices))]
    inversions[cuts - 1] = False
    if inversions.any():
        raise ValueError("Expected sorted and distinct CSR columns within each row")

    natural = np.arange(rows, dtype=np.int32)
    if initial_order is None:
        order = natural
    else:
        if (initial_order.shape != (rows,) or initial_order.dtype != torch.int32
                or initial_order.device.type != "cpu"):
            raise ValueError("Expected a CPU int32 initial row permutation")
        order = initial_order.resolve_neg().numpy()
        if not np.array_equal(np.sort(order), natural):
            raise ValueError("Expected distinct original row IDs")
    result = np.empty_like(natural)
    counts = [0, 0, 0]
    baseline_proxy = selected_proxy = 0
    for start in range(0, rows, _BAND_ROWS):
        band = order[start:start + _BAND_ROWS]
        local = [indices[bounds[row]:bounds[row + 1]] for row in band]
        degrees = bounds[band + 1] - bounds[band]
        selected = np.arange(len(band), dtype=np.int32)
        score = _panel_proxy(local, selected, minimum)
        baseline_proxy += score
        choice = 0
        if len(band) > _PANEL_ROWS and degrees.any():
            for variant, signature in enumerate((1, _COARSE_WIDTH), start=1):
                clustered = _cluster_band(local, degrees, signature)
                trial = _panel_proxy(local, clustered, minimum)
                if trial < score:
                    selected, score, choice = clustered, trial, variant
        result[start:start + len(band)] = band[selected]
        selected_proxy += score
        counts[choice] += 1
    return AdaptiveSDDMMOrder(torch.from_numpy(result), *counts, baseline_proxy, selected_proxy)
