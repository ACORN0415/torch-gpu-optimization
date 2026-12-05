"""Compare repeated validation and prebound host launches for the same SpMM kernels."""

import argparse
import csv
from functools import partial
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import torch

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.spmm.sparse_spmm_empty_runs import (
    bind_empty_run_hybrid_spmm, make_empty_run_fill_plan,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import SYNTHETIC, synthetic, timed_eager
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (
    bind_hybrid_spmm, bucket_spmm_tile_k, hybrid_spmm, make_spmm_tiles,
    pack_spmm_residual_rows, prepare_spmm_weights,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


METHODS = ("grouped", "grouped-bound", "runs-fused-plan", "runs-fused-bound",
           "runs-separate-plan", "runs-separate-bound")


def timed_enqueue(fn, calls):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    repeat(fn, calls)
    elapsed = perf_counter_ns() - start
    torch.cuda.synchronize()
    return elapsed / (1000 * calls)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--layout", choices=SYNTHETIC, default="runs")
    parser.add_argument("--shape", type=int, nargs=2, default=(8192, 8192))
    parser.add_argument("--widths", type=int, nargs="+", default=(64, 67))
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--input-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=METHODS)
    parser.add_argument("--profile-clock", choices=("eager", "graph"), default="eager")
    args = parser.parse_args()
    if min(*args.shape, *args.widths, args.calls, args.rounds) < 1:
        parser.error("require positive dimensions, calls, and rounds")
    if (args.profile is None) == (args.out is None):
        parser.error("select output CSV or a method to profile")
    if args.profile and (len(args.widths) != 1 or len(args.seeds) != 1):
        parser.error("select one width and seed for profiling")

    torch.set_num_threads(2)
    dtype = torch.float16 if args.input_dtype == "fp16" else torch.bfloat16
    if args.matrix is not None:
        offsets_cpu, cols_cpu, _, shape = load_matrix(args.matrix)
    else:
        offsets_cpu, cols_cpu, shape = synthetic(args.layout, *args.shape)
    cpu_plan = bucket_spmm_tile_k(pack_spmm_residual_rows(
        offsets_cpu, make_spmm_tiles(offsets_cpu, cols_cpu, minimum=0.125, cluster=True, compact=True),
    ))
    offsets, cols, plan = offsets_cpu.cuda(), cols_cpu.cuda(), cpu_plan.to("cuda")
    results = []
    for width in args.widths:
        run_plan = make_empty_run_fill_plan(offsets_cpu, cpu_plan, width).to("cuda")
        for seed in args.seeds:
            rng = random.Random(seed)
            torch.manual_seed(seed)
            values = torch.randn(cols.numel(), device="cuda", dtype=dtype)
            dense = torch.randn((shape[1], width), device="cuda", dtype=dtype)
            out = torch.empty((shape[0], width), device="cuda", dtype=torch.float32)
            prepared = prepare_spmm_weights(offsets, values, plan)
            operands = (offsets, cols, values, dense, prepared)
            opts = dict(out=out, small_tail=True, num_warps=2)
            constructors = {
                "grouped": lambda: partial(hybrid_spmm, *operands, **opts),
                "grouped-bound": lambda: bind_hybrid_spmm(*operands, **opts),
                "runs-fused-plan": lambda: bind_empty_run_hybrid_spmm(
                    *operands, run_plan, fuse_run_fill=True, **opts),
                "runs-fused-bound": lambda: bind_empty_run_hybrid_spmm(
                    *operands, run_plan, fuse_run_fill=True, prebind_launch=True, **opts),
                "runs-separate-plan": lambda: bind_empty_run_hybrid_spmm(*operands, run_plan, **opts),
                "runs-separate-bound": lambda: bind_empty_run_hybrid_spmm(
                    *operands, run_plan, prebind_launch=True, **opts),
            }
            methods, setup_us = {}, {}
            for name, construct in constructors.items():
                started = perf_counter_ns()
                methods[name] = construct()
                setup_us[name] = (perf_counter_ns() - started) / 1000

            if args.profile:
                fn = methods[args.profile]
                fn()
                torch.cuda.synchronize()
                profile(fn, args.profile_clock == "graph")
                return
            reference = methods["grouped"]().clone()
            graphs = {}
            for name, fn in methods.items():
                out.fill_(float("nan"))
                torch.testing.assert_close(fn(), reference, atol=0., rtol=0.)
                graphs[name], _ = capture(lambda: repeat(fn, args.calls))
            dense.neg_()
            reference = methods["grouped"]().clone()
            for graph in graphs.values():
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(out, reference, atol=0., rtol=0.)

            names = list(methods)
            for clock in ("graph-gpu", "eager-wall", "host-enqueue"):
                samples = {name: [] for name in names}
                for _ in range(args.rounds):
                    rng.shuffle(names)
                    for name in names:
                        if clock == "graph-gpu":
                            time = timed_replay(graphs[name], args.calls)
                        elif clock == "eager-wall":
                            time = timed_eager(methods[name], args.calls)
                        else:
                            time = timed_enqueue(methods[name], args.calls)
                        samples[name].append(time)
                for name, times in samples.items():
                    results.append(dict(matrix=args.matrix.name if args.matrix else args.layout,
                                        rows=shape[0], cols=shape[1], nnz=cols.numel(), width=width,
                                        seed=seed, input_dtype=args.input_dtype, run_rows=run_plan.run_rows,
                                        method=name, clock=clock,
                                        setup_us=setup_us[name], median_us=median(times),
                                        rounds_us=" ".join(f"{time:.5f}" for time in times)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
