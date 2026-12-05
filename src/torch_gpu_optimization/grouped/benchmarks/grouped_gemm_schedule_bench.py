"""Compare direct and mapped grouped GEMM at identical tile settings."""

import argparse
import csv
import json
from functools import partial
from pathlib import Path
import subprocess
from time import perf_counter

import torch
import triton

from torch_gpu_optimization.grouped.reference.grouped_gemm import (
    build_tile_map,
    grouped_gemm_direct,
    grouped_gemm_mapped,
)
from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_graph_bench import reference


def routing_counts(rows, experts, routing):
    if routing == "balanced":
        return [rows // experts + (index < rows % experts) for index in range(experts)]
    if routing == "skewed":
        hot = rows * 3 // 4
        return [hot, *routing_counts(rows - hot, experts - 1, "balanced")]
    active = min(4, experts)
    return [*routing_counts(rows, active, "balanced"), *([0] * (experts - active))]


def capture(method):
    method()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        method()
    return graph


def sample(method, clock, iterations, start, end):
    if clock == "graph-gpu":
        start.record()
        for _ in range(iterations):
            method()
        end.record()
        end.synchronize()
        return start.elapsed_time(end) * 1000 / iterations
    torch.cuda.synchronize()
    before = perf_counter()
    for _ in range(iterations):
        method()
    torch.cuda.synchronize()
    return (perf_counter() - before) * 1e6 / iterations


def measure_case(a, weights, offsets, expected, config, repeats, iterations, phase, reuse_count):
    out = torch.empty((a.shape[0], weights.shape[-1]), dtype=a.dtype, device=a.device)
    direct = partial(grouped_gemm_direct, a, weights, offsets, out=out, config=config)
    if reuse_count:
        def direct_bundle():
            for _ in range(reuse_count):
                direct()
            return out

        def mapped_bundle():
            current_map = build_tile_map(offsets, a.shape[0], config["BLOCK_M"])
            for _ in range(reuse_count):
                grouped_gemm_mapped(a, weights, offsets, tile_map=current_map, out=out, config=config)
            return out

        def selected_bundle():
            # Trial rule uses host-visible shape and a caller-supplied reuse count.
            if (reuse_count >= 8 and weights.shape[0] == 8 and a.shape[0] == 1024
                    and config["BLOCK_M"] == 32):
                return mapped_bundle()
            return direct_bundle()

        methods = {"direct-bundle": direct_bundle, "mapped-bundle": mapped_bundle,
                   "selected-bundle": selected_bundle}
    else:
        tile_map = build_tile_map(offsets, a.shape[0], config["BLOCK_M"])
        methods = {
            "direct": direct,
            "mapped-rebuilt": partial(grouped_gemm_mapped, a, weights, offsets, out=out, config=config),
            "mapped-reused": partial(grouped_gemm_mapped, a, weights, offsets, tile_map=tile_map,
                                     out=out, config=config),
            "build": partial(build_tile_map, offsets, a.shape[0], config["BLOCK_M"], out=tile_map),
        }

    for name, method in methods.items():
        if name != "build":
            torch.testing.assert_close(method(), expected, rtol=0.003, atol=0.01)
    graphs = {name: capture(method) for name, method in methods.items()}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = tuple(methods)
    for clock in ("graph-gpu", "eager-wall"):
        calls = {name: graph.replay for name, graph in graphs.items()} if clock == "graph-gpu" else methods
        for repeat in range(repeats):
            shift = (repeat + phase) % len(names)
            for name in names[shift:] + names[:shift]:
                yield clock, repeat + 1, name, round(sample(calls[name], clock, iterations, start, end), 4)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, nargs="+", default=(64, 256, 1024, 4096, 8192))
    parser.add_argument("--experts", type=int, nargs="+", default=(8, 32, 128))
    parser.add_argument("--k", type=int, default=256)
    parser.add_argument("--n", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--reuse-counts", type=int, nargs="+",
                        help="Time bundles of this many GEMMs per fresh map.")
    args = parser.parse_args()
    if min(args.rows) < 1 or min(args.experts) < 2 or min(args.k, args.n, args.repeats, args.iterations) < 1:
        parser.error("positive sizes and timing counts and at least two experts are required")

    if args.reuse_counts and min(args.reuse_counts) < 1:
        parser.error("reuse counts must be positive")
    torch.manual_seed(31 + args.phase)
    torch.backends.cuda.matmul.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = dict(vars(args), out=str(args.out), torch=str(torch.__version__), triton=triton.__version__,
                    device=torch.cuda.get_device_name(),
                    source_commit=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                        text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (args.out / "schedule.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        header = ("experts", "rows", "k", "n", "block_m", "block_n", "routing",
                  "clock", "repeat", "method", "us")
        writer.writerow((*header, "reuse_count") if args.reuse_counts else header)
        for experts in args.experts:
            weights = torch.randn(experts, args.n, args.k, device="cuda", dtype=torch.float16).transpose(-1, -2)
            for rows in args.rows:
                a = torch.randn(rows, args.k, device="cuda", dtype=torch.float16)
                for routing in ("balanced", "skewed", "sparse"):
                    counts = routing_counts(rows, experts, routing)
                    offsets = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
                    expected = reference(a, weights, counts)
                    for bm, bn in ((16, 64), (32, 128)):
                        config = dict(BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=32)
                        prefix = experts, rows, args.k, args.n, bm, bn, routing
                        for reuse in args.reuse_counts or (None,):
                            for result in measure_case(a, weights, offsets, expected, config, args.repeats,
                                                       args.iterations, args.phase, reuse):
                                row = (*prefix, *result)
                                writer.writerow((*row, reuse) if reuse else row)
                file.flush()
                print(experts, rows, "complete", flush=True)


if __name__ == "__main__":
    main()
