"""Profile reusable CSR SpMM plans once for a fixed CUDA feature layout."""

from dataclasses import dataclass
from functools import partial
from statistics import median
from typing import Callable

import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import _compact_columns_for_max
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import group_empty_spmm_rows, hybrid_spmm, make_spmm_tiles, pack_spmm_residual_rows
from torch_gpu_optimization.sparse.spmm.sparse_spmm_packed import PackedSpMMRows, make_packed_spmm_rows, packed_csr_spmm


@dataclass(frozen=True)
class TunedCSRSpMM:
    method: str
    timings_us: tuple
    column_dtype: torch.dtype
    _dense_shape: tuple
    _dense_stride: tuple
    _device: torch.device
    _dtype: torch.dtype
    _run: Callable

    def __call__(self, dense, *, out=None):
        if (dense.shape != self._dense_shape or dense.stride() != self._dense_stride
                or dense.device != self._device or dense.dtype != self._dtype or dense.requires_grad):
            raise ValueError("Expected the same inference feature layout used for tuning")
        return self._run(dense, out=out)


def _spmm_candidates(offsets, columns, values, width, *, encoded_columns=None):
    # CPU metadata is fixed; each bound implementation reads the current values.
    block_n = 32 if width <= 32 else 64
    offsets_cuda = offsets.to(values.device)
    stored_columns = columns if encoded_columns is None else encoded_columns
    columns_cuda = stored_columns.to(values.device)
    simt = partial(packed_csr_spmm, offsets_cuda, columns_cuda, values, block_n=block_n)
    nonempty = offsets.diff() > 0
    active = torch.where(nonempty)[0].int()
    empty = torch.where(~nonempty)[0].int()
    regular = PackedSpMMRows(torch.cat((active, empty)).to(values.device), 0, active.numel(), 16,
                             columns.numel())
    methods = {"csr-w1": partial(simt, plan=regular, num_warps=1)}
    for limit, pack_rows, warps in ((4, 8, 2), (16, 4, 1)):
        cpu = make_packed_spmm_rows(offsets, max_short=limit)
        if cpu.short_count:
            methods[f"packed-{limit}"] = partial(simt, plan=cpu.to(values.device),
                                                 rows_per_cta=pack_rows, num_warps=warps)
    # The Tensor Core implementation puts the output-column tiles in grid Y.
    if width > block_n * 65535:
        return methods
    ordered = columns[:-1] < columns[1:]
    starts = offsets[1:-1]
    ordered[starts[(starts > 0) & (starts < columns.numel())].long() - 1] = True
    cpu = make_spmm_tiles(offsets, columns, minimum=0.125, cluster=True, compact=True) if ordered.all() else None
    if cpu is not None and cpu.bases.numel():
        hybrid = partial(hybrid_spmm, offsets_cuda, columns_cuda, values, block_n=block_n, num_warps=2)
        cpu = group_empty_spmm_rows(offsets, cpu)
        gpu = cpu.to(values.device)
        methods["hybrid"] = partial(hybrid, plan=gpu)
        for limit, pack_rows in ((4, 8), (8, 4)):
            packed = pack_spmm_residual_rows(offsets, cpu, max_short=limit, rows_per_cta=pack_rows)
            if packed.short_count:
                reordered = gpu._replace(residual=packed.tiles.residual.to(values.device))
                methods[f"hybrid-packed-{limit}"] = partial(hybrid, plan=packed._replace(tiles=reordered))
    return methods


def tune_csr_spmm(offsets, columns, values, sample, *, rounds=5, replays=50, products_per_graph=1,
                  compact_indices=False):
    """Select a graph-oriented FP32-output SpMM implementation for fixed CPU CSR.

    Tuning runs outside graph capture and uses the sample's CUDA device and
    strides. The returned callable retains the winning plan and the original
    values tensor. Replace the callable if CSR structure or the dense layout
    changes. Repeated calls may reuse a supplied contiguous, non-aliasing out.
    Use finite values and dense features. Unsorted or repeated columns use
    the SIMT candidates, which preserve the original entries.
    replays is the number of products per timing sample. products_per_graph
    sets the maximum graph size, with equal batches dividing replays.
    compact_indices uses the narrowest direct column encoding, while CPU
    planning and device row offsets continue to use int32.
    """
    if (offsets.ndim != 1 or not offsets.numel() or columns.ndim != 1 or values.shape != columns.shape
            or any(t.device.type != "cpu" or t.dtype != torch.int32 for t in (offsets, columns))
            or not values.is_cuda or values.dtype not in (torch.float16, torch.bfloat16)
            or not values.is_contiguous() or values.requires_grad
            or sample.ndim != 2 or sample.dtype != values.dtype or sample.device != values.device
            or sample.stride(1) != 1 or sample.stride(0) < sample.shape[1] or sample.requires_grad):
        raise ValueError("Expected CPU int32 CSR and compatible CUDA FP16/BF16 inference tensors")
    if (offsets[0].item() != 0 or offsets[-1].item() != columns.numel()
            or (offsets[1:] < offsets[:-1]).any()):
        raise ValueError("Invalid CSR offsets or columns for the supplied dense rows")
    column_max = -1
    if columns.numel():
        limits = torch.aminmax(columns)
        column_max = limits.max.item()
        if limits.min.item() < 0 or column_max >= sample.shape[0]:
            raise ValueError("Invalid CSR offsets or columns for the supplied dense rows")
    if type(compact_indices) is not bool:
        raise ValueError("Expected a boolean compact_indices option")
    if type(rounds) is not int or type(replays) is not int or rounds < 1 or replays < 1:
        raise ValueError("Tuning rounds and replays must be positive integers")
    if type(products_per_graph) is not int or not 1 <= products_per_graph <= 32:
        raise ValueError("Expected between 1 and 32 products per tuning graph")
    graph_products = next(size for size in range(min(products_per_graph, replays), 0, -1)
                          if replays % size == 0)

    with torch.cuda.device(sample.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("Tune CSR SpMM before capturing a CUDA graph")
        stored_columns = _compact_columns_for_max(columns, column_max) if compact_indices else columns
        methods = _spmm_candidates(offsets, columns, values, sample.shape[1], encoded_columns=stored_columns)
        names = tuple(methods)
        winner = names[0]
        timings = ()
        if len(names) > 1 and offsets.numel() > 1 and sample.shape[1]:
            scratch = sample.new_empty((offsets.numel() - 1, sample.shape[1]), dtype=torch.float32)
            capture_stream = torch.cuda.Stream(device=sample.device)
            graphs = {}
            for method in methods.values():
                # Resolve all JIT compilation and compiler-side allocation before capture.
                method(sample, out=scratch)
            capture_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(capture_stream):
                for name, method in methods.items():
                    graph = torch.cuda.CUDAGraph()
                    graph.capture_begin()
                    try:
                        for _ in range(graph_products):
                            method(sample, out=scratch)
                    finally:
                        graph.capture_end()
                    graphs[name] = graph

            samples = {name: [] for name in names}
            events = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for name in names}
            for round_id in range(rounds):
                pivot = round_id % len(names)
                order = names[pivot:] + names[:pivot]
                for name in order:
                    graph = graphs[name]
                    methods[name](sample, out=scratch)
                    start, stop = events[name]
                    start.record()
                    for _ in range(replays // graph_products):
                        graph.replay()
                    stop.record()
                # All work uses the caller's stream; the last stop covers the round.
                events[order[-1]][1].synchronize()
                for name in names:
                    start, stop = events[name]
                    samples[name].append(start.elapsed_time(stop) * 1000 / replays)
            timings = tuple((name, median(samples[name])) for name in names)
            winner = min(timings, key=lambda item: item[1])[0]
    return TunedCSRSpMM(winner, timings, stored_columns.dtype, tuple(sample.shape), sample.stride(),
                        sample.device, sample.dtype, methods[winner])
