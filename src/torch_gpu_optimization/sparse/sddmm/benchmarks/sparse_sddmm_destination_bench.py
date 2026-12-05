"""Measure compact CSR destinations in the same hybrid SDDMM launch."""

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess
from time import perf_counter_ns

import torch
import triton

from torch_gpu_optimization._paths import REPO_ROOT

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_tile_tail_bench import (
    check_output, fixture, wide_reference,
)
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import bind_sampled_dot_hybrid, make_hybrid_plan
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import timed_eager
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


METHODS = {
    "int32": {},
    "compact": {"compact_destinations": True},
    "segment": {"compact_segment_destinations": True},
}


def prepare(offsets, columns, shape, names, repeats):
    def plan(name):
        return make_hybrid_plan(offsets, columns, shape, minimum=64, panel_columns=True, compact_tail=True,
                                compact_mapping=True, tail_order="csr", tail_row_segment_size=16,
                                tail_row_min_run=8, **METHODS[name]).to("cuda")

    plans = {name: plan(name) for name in names}
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    for turn in range(repeats):
        first = turn % len(names)
        for name in names[first:] + names[:first]:
            start = perf_counter_ns()
            prepared = plan(name)
            torch.cuda.synchronize()
            samples[name].append((perf_counter_ns() - start) / 1e6)
            del prepared
    return plans, {name: median(values) for name, values in samples.items()}


def destination_metrics(plan):
    bases = plan.tail_destination_bases
    segmented = plan.tail_segment_destinations
    size = plan.destinations.nbytes + (0 if bases is None else bases.nbytes)
    if segmented is not None:
        # A third int32 word in each CSR segment descriptor stores its base.
        return "segment-u8", size + segmented.nbytes + plan.tail_segments.shape[0] * 4
    if bases is not None:
        return "group-u16", size
    return ("int32" if size else "identity"), size


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, default=Path("."))
    parser.add_argument("--fixtures", nargs="+", default=("mixed:1024", "irregular:4096"))
    parser.add_argument("--widths", nargs="+", type=int, default=(32, 64, 79, 128, 257))
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--grids", choices=("separate", "one"), nargs="+", default=("separate", "one"))
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--preparations", type=int, default=4)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=("int32", "compact"))
    parser.add_argument("--order-seed", type=int, default=0, help="Offset for randomized timing order")
    parser.add_argument("--profile", choices=METHODS)
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("choose CSV output or one profiling method")
    if min(*args.widths, args.calls, args.rounds, args.preparations) < 1 or max(args.widths) > 1024:
        parser.error("expected positive repetitions and feature widths in [1, 1024]")
    if args.profile and any(len(x) != 1 for x in (args.fixtures, args.widths, args.seeds, args.grids)):
        parser.error("profiling uses one fixture, feature width, seed and grid type")

    names = (args.profile,) if args.profile else tuple(dict.fromkeys(("int32", *args.methods)))
    torch.set_num_threads(2)
    torch.cuda.init()
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    records = []
    for case in args.fixtures:
        for seed in args.seeds:
            offsets, columns, shape = fixture(case, seed, args.matrix_dir)
            plans, plan_ms = prepare(offsets, columns, shape, names, args.preparations)
            rows = torch.arange(shape[0], dtype=torch.int32).repeat_interleave(offsets.diff()).cuda()
            cols = columns.cuda()
            for width in args.widths:
                torch.manual_seed(seed)
                a, b = [torch.randn((size, width), dtype=dtype, device="cuda") for size in shape]
                if not args.profile:
                    expected, magnitudes = wide_reference(a, b, rows, cols)
                for grid in args.grids:
                    methods = {name: bind_sampled_dot_hybrid(
                        a, b, plan, out=torch.empty_like(cols, dtype=torch.float32), tail_split_features=True,
                        tail_fuse_queues=True, fuse_tile_tail=grid == "one",
                    ) for name, plan in plans.items()}
                    if args.profile:
                        fn = methods[args.profile]
                        fn()
                        torch.cuda.synchronize()
                        profile(fn, True)
                        return

                    outputs = {name: fn() for name, fn in methods.items()}
                    errors = {name: check_output(value, expected, magnitudes) for name, value in outputs.items()}
                    for name, output in outputs.items():
                        if name != "int32":
                            torch.testing.assert_close(outputs["int32"].view(torch.int32), output.view(torch.int32),
                                                       rtol=0, atol=0)
                    graphs = {name: capture(partial(repeat, fn, args.calls)) for name, fn in methods.items()}
                    a.neg_()
                    for graph, replayed in graphs.values():
                        replayed.fill_(float("nan"))
                        graph.replay()
                        check_output(replayed, -expected, magnitudes)
                    for name, (_, output) in graphs.items():
                        if name != "int32":
                            torch.testing.assert_close(graphs["int32"][1].view(torch.int32), output.view(torch.int32),
                                                       rtol=0, atol=0)

                    rng = random.Random(seed + args.order_seed)
                    for clock in ("graph-gpu", "eager-wall"):
                        samples = {name: [] for name in methods}
                        order = list(methods)
                        for _ in range(args.rounds):
                            rng.shuffle(order)
                            for name in order:
                                elapsed = (timed_replay(graphs[name][0], args.calls) if clock == "graph-gpu"
                                           else timed_eager(methods[name], args.calls))
                                samples[name].append(elapsed)
                        for name, plan in plans.items():
                            encoding, destination_bytes = destination_metrics(plan)
                            records.append(dict(
                                fixture=case, rows=shape[0], cols=shape[1], nnz=plan.nnz, dtype=args.dtype,
                                seed=seed, width=width, grid=grid, clock=clock, method=name,
                                median_us=median(samples[name]), rounds_us=" ".join(f"{v:.5f}" for v in samples[name]),
                                compact_active=encoding in ("group-u16", "segment-u8"), encoding=encoding,
                                plan_bytes=plan.nbytes, destination_bytes=destination_bytes,
                                tail_edges=plan.tail_cols.numel(), flat_edges=plan.tail_rows.numel(),
                                tile_ctas=plan.blocks.shape[0], prepare_ms=plan_ms[name],
                                fp64_max_abs_error=errors[name][0], fp64_max_error_in_eps=errors[name][1],
                            ))
                    a.neg_()
            print(case, args.dtype, seed, "passed", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    sources = (Path(__file__), Path(__file__).parents[1] / "sparse_sddmm.py",
               Path(__file__).parents[1] / "sparse_sddmm_hybrid.py")
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        source_sha256={str(path.resolve().relative_to(REPO_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sources},
        matrix_sha256={name: hashlib.sha256((args.matrix_dir / name).read_bytes()).hexdigest()
                       for name in args.fixtures if ":" not in name},
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True,
        ).splitlines(),
        methods=names, fixtures=args.fixtures, seeds=args.seeds, widths=args.widths, grids=args.grids, dtype=args.dtype,
        rounds=args.rounds, calls=args.calls, preparations=args.preparations, order_seed=args.order_seed,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
