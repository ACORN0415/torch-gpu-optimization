"""Offline timing of Tensor Core and residual hybrid SpMM branch settings."""

from functools import partial
from statistics import median
from typing import NamedTuple

import torch

from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import KBucketedSpMM, PackedResidualSpMM, SpMMTiles, hybrid_spmm


class SpMMWarpTiming(NamedTuple):
    warps: int
    median_us: float
    samples_us: tuple[float, ...]


class TunedSpMMBranchWarps(NamedTuple):
    num_warps: int
    residual_warps: int
    tensor_timings: tuple[SpMMWarpTiming, ...]
    residual_timings: tuple[SpMMWarpTiming, ...]


def _spmm_branch_views(plan):
    packed = plan if isinstance(plan, PackedResidualSpMM) else None
    tiles = packed.tiles if packed is not None else plan
    bucketed = tiles if isinstance(tiles, KBucketedSpMM) else None
    tiles = bucketed.tiles if bucketed is not None else tiles
    if not isinstance(tiles, SpMMTiles):
        raise ValueError("Expected a hybrid SpMM plan")

    tensor_tiles = tiles._replace(residual=tiles.residual[:0], empty_rows=tiles.empty_rows[:0])
    residual_tiles = tiles._replace(bases=tiles.bases[:0], neighbors=tiles.neighbors[:0], mapping=tiles.mapping[:0],
                                   tile_rows=tiles.tile_rows[:0])
    tensor = bucketed._replace(tiles=tensor_tiles) if bucketed is not None else tensor_tiles
    residual = KBucketedSpMM(residual_tiles, 0, 0) if bucketed is not None else residual_tiles
    if packed is not None:
        residual = packed._replace(tiles=residual)
    return tensor, residual, bool(tiles.bases.numel()), bool(tiles.residual.numel() or tiles.empty_rows.numel())


def _time_spmm_branch(methods, device, rounds, replays, products_per_graph):
    names = tuple(methods)
    current = torch.cuda.current_stream(device)
    capture_stream = torch.cuda.Stream(device=device)
    for method in methods.values():
        method()
    capture_stream.wait_stream(current)
    graphs = {}
    with torch.cuda.stream(capture_stream):
        for name, method in methods.items():
            graph = torch.cuda.CUDAGraph()
            graph.capture_begin()
            try:
                for _ in range(products_per_graph):
                    method()
            finally:
                graph.capture_end()
            graphs[name] = graph
    current.wait_stream(capture_stream)

    samples = {name: [] for name in names}
    events = {name: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for name in names}
    products = replays * products_per_graph
    for batch in range(rounds):
        pivot = batch % len(names)
        order = names[pivot:] + names[:pivot]
        for name in order:
            methods[name]()
            start, stop = events[name]
            start.record()
            for _ in range(replays):
                graphs[name].replay()
            stop.record()
        events[order[-1]][1].synchronize()
        for name, (start, stop) in events.items():
            samples[name].append(start.elapsed_time(stop) * 1000 / products)
    return tuple(SpMMWarpTiming(warps, median(samples[warps]), tuple(samples[warps])) for warps in names)


@torch.inference_mode()
def tune_spmm_branch_warps(offsets, columns, values, sample, plan, *, block_n=64, small_tail=False,
                           output_alignment=1, output_dtype=torch.float32, bias=None, relu=False,
                           rounds=5, replays=2, products_per_graph=16):
    """Time the two branches independently on the sample's CUDA device.

    Tensor Core candidates use two and four warps. Residual candidates use
    one, two, and four warps, including the plan's packed rows and fills.
    Every latency sample averages replays of a graph of products_per_graph
    calls. Timing excludes compilation, allocation and graph construction.

    The returned pair is suitable for hybrid_spmm's num_warps and
    residual_warps parameters with the same layout, plan and epilogue.
    Use the pair as a separate-launch candidate in an end-to-end measurement.
    Empty branches have an empty timing tuple and default to four warps.
    """
    if not isinstance(sample, torch.Tensor) or not sample.is_cuda or sample.ndim != 2 or sample.requires_grad:
        raise ValueError("Expected a CUDA dense inference sample")
    if type(rounds) is not int or type(replays) is not int or rounds < 1 or replays < 1:
        raise ValueError("Expected positive tuning rounds and graph replays")
    if type(products_per_graph) is not int or not 1 <= products_per_graph <= 32:
        raise ValueError("Expected 1 to 32 products per graph")
    if type(output_alignment) is not int or output_alignment not in (1, 16, 32):
        raise ValueError("Expected output alignment of 1, 16 or 32 elements")
    if output_dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Expected FP32, FP16 or BF16 output dtype")
    if offsets.ndim != 1 or not offsets.numel():
        raise ValueError("Expected CSR offsets with a terminal entry")

    tensor, residual, has_tensor, has_residual = _spmm_branch_views(plan)
    tensor_timings, residual_timings = (), ()
    with torch.cuda.device(sample.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("Tune SpMM branch warp counts outside CUDA Graph capture")
        width = sample.shape[1]
        if width and (has_tensor or has_residual):
            stride = ((width + output_alignment - 1) // output_alignment) * output_alignment
            scratch = sample.new_empty((offsets.numel() - 1, stride), dtype=output_dtype)[:, :width]
            run = partial(hybrid_spmm, offsets, columns, values, sample, block_n=block_n, small_tail=small_tail,
                          output_alignment=output_alignment, output_dtype=output_dtype,
                          bias=bias, relu=relu, out=scratch)
            if has_tensor:
                # Request the split-path specialization. This view has no residual launch.
                methods = {warps: partial(run, tensor, num_warps=warps, residual_warps=4) for warps in (2, 4)}
                tensor_timings = _time_spmm_branch(methods, sample.device, rounds, replays, products_per_graph)
            if has_residual:
                methods = {warps: partial(run, residual, residual_warps=warps) for warps in (1, 2, 4)}
                residual_timings = _time_spmm_branch(methods, sample.device, rounds, replays, products_per_graph)
    best_tensor = min(tensor_timings, key=lambda timing: timing.median_us).warps if tensor_timings else 4
    best_residual = min(residual_timings, key=lambda timing: timing.median_us).warps if residual_timings else 4
    return TunedSpMMBranchWarps(best_tensor, best_residual, tensor_timings, residual_timings)
