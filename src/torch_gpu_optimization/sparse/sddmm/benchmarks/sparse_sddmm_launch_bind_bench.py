"""Measure allocation, checked output reuse and fixed launches for the same hybrid SDDMM."""

import argparse
import csv
from functools import partial
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import (
    bind_sampled_dot_hybrid, make_column_groups, make_hybrid_plan, make_row_pairs, sampled_dot_hybrid,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import timed_eager
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_launch_bind_bench import timed_enqueue
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


METHODS = ("allocate", "reuse-out", "prebound")


def mixed_mask(rows, columns, seed):
    rng = np.random.default_rng(seed)
    ranges = []
    for row in range(rows):
        panel = row // 16
        start = panel * 23 % max(1, columns - 15)
        block = np.arange(start, min(start + 16, columns)) if panel % 2 == 0 else np.empty(0, dtype=int)
        noise = rng.choice(columns, min(columns, (3, 17, 31, 0)[row % 4]), replace=False)
        ranges.append(np.union1d(block, noise))
    offsets = np.r_[np.int32(0), np.cumsum([len(columns) for columns in ranges], dtype=np.int32)]
    return torch.from_numpy(offsets), torch.from_numpy(np.concatenate(ranges).astype(np.int32)), (rows, columns)


def csr_reference(a, b, rows, cols):
    output = torch.empty_like(cols, dtype=torch.float32)
    batch = max(1, 2**20 // a.shape[1])
    for first in range(0, cols.numel(), batch):
        last = first + batch
        output[first:last] = (a[rows[first:last]].double() * b[cols[first:last]].double()).sum(1)
    return output


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--shape", type=int, nargs=2, default=(1024, 2048))
    parser.add_argument("--widths", type=int, nargs="+", default=(64, 73))
    parser.add_argument("--input-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--queues", choices=("flat", "split", "fused"), nargs="+", default=("flat", "split", "fused"))
    parser.add_argument("--grouping", choices=("none", "row", "key", "key-row-major"), default="none")
    parser.add_argument("--pitch-padding", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=METHODS)
    parser.add_argument("--profile-clock", choices=("eager", "graph"), default="eager")
    args = parser.parse_args()
    if min(*args.shape, *args.widths, args.calls, args.rounds) < 1 or max(args.widths) > 1024 or args.pitch_padding < 0:
        parser.error("invalid shape, feature width, pitch padding, calls, or rounds")
    if (args.out is None) == (args.profile is None):
        parser.error("select output CSV or a method to profile")
    if args.profile and any(len(x) != 1 for x in (args.queues, args.widths, args.seeds)):
        parser.error("select one queue setup, width, and seed to profile")

    torch.set_num_threads(2)
    dtype = torch.float16 if args.input_dtype == "fp16" else torch.bfloat16
    if args.matrix:
        offsets, columns, _, shape = load_matrix(args.matrix)
    else:
        offsets, columns, shape = mixed_mask(*args.shape, seed=718)
    rows = torch.arange(shape[0], dtype=torch.int32).repeat_interleave(offsets.diff()).cuda()
    cols = columns.cuda()
    records = []
    for queue in args.queues:
        segmented = queue != "flat"
        cpu = make_hybrid_plan(offsets, columns, shape, minimum=128, tail_order="csr", compact_mapping=True,
                               compact_tail=True, tail_row_segment_size=16 if segmented else 0,
                               tail_row_min_run=8 if segmented else 0)
        plan = cpu.to("cuda")
        opts = dict(tail_fuse_queues=queue == "fused", tail_edges_per_program=8, tail_num_warps=2,
                    tail_segment_edges_per_program=8, tail_segment_num_warps=2, tail_split_features=True)
        if args.grouping == "row":
            opts["pairs"] = make_row_pairs(cpu, max_tiles=4).to("cuda")
        elif args.grouping.startswith("key"):
            opts["key_groups"] = make_column_groups(cpu, max_tiles=4).to("cuda")
            opts["key_row_major"] = args.grouping == "key-row-major"
        queue_counts = dict(tile_count=len(cpu.blocks), tail_edges=len(cpu.tail_cols), flat_edges=len(cpu.tail_rows),
                            segment_count=0 if cpu.tail_segments is None
                            else len(cpu.tail_segments) - int(cpu.tail_flat_edges is None))
        for width in args.widths:
            for seed in args.seeds:
                rng = random.Random(seed)
                torch.manual_seed(seed)
                pitch = args.pitch_padding
                a = torch.randn((shape[0], width + pitch), device="cuda", dtype=dtype)[:, :width]
                b = torch.randn((shape[1], width + (pitch + 3 if pitch else 0)), device="cuda", dtype=dtype)[:, :width]
                out = torch.empty(plan.nnz, device="cuda", dtype=torch.float32)
                ordinary = partial(sampled_dot_hybrid, a, b, plan, **opts)
                reused = partial(sampled_dot_hybrid, a, b, plan, out=out, **opts)
                start = perf_counter_ns()
                bound = bind_sampled_dot_hybrid(a, b, plan, out=out, **opts)
                bind_us = (perf_counter_ns() - start) / 1000
                methods = dict(zip(METHODS, (ordinary, reused, bound)))
                if args.profile:
                    fn = methods[args.profile]
                    fn()
                    torch.cuda.synchronize()
                    profile(fn, args.profile_clock == "graph")
                    return

                ref = csr_reference(a, b, rows, cols)
                ordinary_result = ordinary()
                torch.testing.assert_close(ordinary_result, ref, atol=1e-4, rtol=4e-5)
                graphs = {}
                for method, fn in methods.items():
                    out.fill_(float("nan"))
                    torch.testing.assert_close(fn(), ordinary_result, atol=0.0, rtol=0.0)
                    graphs[method] = capture(lambda: repeat(fn, args.calls))
                a.mul_(0.5)
                b.add_(0.125)
                expected = ordinary()
                for graph, graph_out in graphs.values():
                    graph_out.fill_(float("nan"))
                    graph.replay()
                    torch.testing.assert_close(graph_out, expected, atol=0.0, rtol=0.0)

                names = list(methods)
                for clock in ("graph-gpu", "eager-wall", "host-enqueue"):
                    samples = {name: [] for name in names}
                    for _ in range(args.rounds):
                        rng.shuffle(names)
                        for name in names:
                            if clock == "graph-gpu":
                                time = timed_replay(graphs[name][0], args.calls)
                            elif clock == "eager-wall":
                                time = timed_eager(methods[name], args.calls)
                            else:
                                time = timed_enqueue(methods[name], args.calls)
                            samples[name].append(time)
                    for name, times in samples.items():
                        records.append(dict(matrix=args.matrix.name if args.matrix else "mixed",
                                            rows=shape[0], cols=shape[1], nnz=cols.numel(), width=width,
                                            a_pitch=a.stride(0), b_pitch=b.stride(0), seed=seed,
                                            input_dtype=args.input_dtype, queue=queue, grouping=args.grouping,
                                            **queue_counts, method=name, clock=clock,
                                            bind_us=bind_us if name == "prebound" else 0.0,
                                            median_us=median(times), rounds_us=" ".join(f"{t:.5f}" for t in times)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
