"""Compare exact SDDMM scatter maps with fixed work and interleaved CUDA Graph replays."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_tile_tail_bench import check_output, wide_reference
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_column_mapping import decode_column_bitmap, encode_column_bitmap
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import (
    bind_sampled_dot_hybrid, compact_column_bitmap_mapping, compact_tile_mapping, make_hybrid_plan,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
METHODS = ("explicit", "affine", "bitmap")


def make_layouts(offsets, cols, shape, minimum):
    build = partial(make_hybrid_plan, offsets, cols, shape, minimum=minimum, panel_columns=True,
                    tail_order="csr", compact_tail=True, tail_row_segment_size=16,
                    tail_row_min_run=8, compact_segment_destinations=True)
    start = perf_counter_ns()
    explicit = build()
    explicit_us = (perf_counter_ns() - start) / 1000
    start = perf_counter_ns()
    affine = compact_tile_mapping(explicit)
    affine_us = (perf_counter_ns() - start) / 1000
    start = perf_counter_ns()
    selected = compact_column_bitmap_mapping(explicit)
    selection_us = (perf_counter_ns() - start) / 1000
    count = explicit.nnz - explicit.tail_cols.numel()
    encoded = encode_column_bitmap(explicit.mapping, expected_valid=count, nnz=explicit.nnz)
    torch.testing.assert_close(decode_column_bitmap(encoded, expected_valid=count, nnz=explicit.nnz), explicit.mapping)
    bitmap = explicit._replace(mapping=encoded.headers, map_offsets=encoded.destinations) if count else explicit
    # "bitmap" forces the format. The production selector can keep a smaller affine map.
    selected_kind = ("bitmap" if selected.mapping.dtype == torch.int64
                     else "explicit" if selected is explicit else "affine")
    integrated = build(column_bitmap=True)
    for chosen, expected in zip(integrated[2:], selected[2:]):
        torch.testing.assert_close(chosen, expected)
    return dict(zip(METHODS, (explicit, affine, bitmap))), selected_kind, (explicit_us, affine_us, selection_us)


def sample_reference(offsets, cols, a, b, seed):
    count = min(cols.numel(), 8192)
    positions = torch.randperm(cols.numel(), generator=torch.Generator().manual_seed(seed))[:count].sort().values
    rows = torch.searchsorted(offsets[1:].long(), positions, right=True)
    return positions.cuda(), wide_reference(a, b, rows.cuda(), cols[positions].long().cuda())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--features", type=int, nargs="+", default=(32, 79, 128))
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=tuple(DTYPES))
    parser.add_argument("--seeds", type=int, nargs="+", default=(37,))
    parser.add_argument("--minimum", type=int, default=64)
    parser.add_argument("--separate", action="store_true", help="Use separate Tensor Core and SIMT launches")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path)
    target.add_argument("--profile", choices=METHODS)
    args = parser.parse_args()
    if args.profile and any(len(values) != 1 for values in (args.matrices, args.features, args.dtypes, args.seeds)):
        parser.error("profiling takes one matrix, width, dtype and seed")
    rng = random.Random(9542)
    records = []
    torch.set_num_threads(2)
    for path in args.matrices:
        offsets, cols, _, shape = load_matrix(path)
        layouts, selected, setup_times = make_layouts(offsets, cols, shape, args.minimum)
        layouts = {name: plan.to("cuda") for name, plan in layouts.items()}
        explicit = layouts["explicit"]
        for width, dtype, seed in product(args.features, args.dtypes, args.seeds):
            generator = torch.Generator(device="cuda").manual_seed(seed)
            a, b = [torch.randn((size, width), device="cuda", dtype=DTYPES[dtype], generator=generator) for size in shape]
            out = torch.empty(explicit.nnz, device="cuda")
            launches = {
                name: bind_sampled_dot_hybrid(a, b, plan, out=out, fuse_tile_tail=not args.separate,
                                              tail_fuse_queues=True, tail_split_features=True)
                for name, plan in layouts.items()
            }
            positions, reference = sample_reference(offsets, cols, a, b, seed)
            expected = launches["explicit"]().clone()
            max_error, scaled_error = check_output(expected[positions], *reference)
            graphs = {}
            for name, launch in launches.items():
                out.fill_(float("nan"))
                torch.testing.assert_close(launch().view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)
                graphs[name] = capture(partial(repeat, launch, 32))[0]
            a.neg_()
            expected = launches["explicit"]().clone()
            for graph in graphs.values():
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(out.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)
            if args.profile:
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                try:
                    for _ in range(4):
                        graphs[args.profile].replay()
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.cudart().cudaProfilerStop()
                return
            order = list(graphs)
            times = {name: [] for name in graphs}
            for _ in range(9):
                rng.shuffle(order)
                for name in order:
                    times[name].append(timed_replay(graphs[name], 32))
            for name, layout in layouts.items():
                map_bytes = layout.mapping.nbytes
                if layout.map_offsets is not None:
                    map_bytes += layout.map_offsets.nbytes
                records.append(dict(matrix=path.name, features=width, dtype=dtype, seed=seed, minimum=args.minimum,
                                    separate=args.separate, tiles=len(explicit.blocks), nnz=explicit.nnz,
                                    tile_edges=explicit.nnz - explicit.tail_cols.numel(), method=name, selected=selected,
                                    explicit_build_us=setup_times[0], affine_conversion_us=setup_times[1],
                                    adaptive_selection_us=setup_times[2], plan_bytes=layout.nbytes, map_bytes=map_bytes,
                                    fp64_samples=positions.numel(), max_abs_error=max_error, scaled_error=scaled_error,
                                    graph_us=median(times[name]), rounds_us=" ".join(f"{x:.5f}" for x in times[name])))
            print(path.name, width, dtype, seed, selected, {n: round(median(t), 3) for n, t in times.items()}, flush=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
