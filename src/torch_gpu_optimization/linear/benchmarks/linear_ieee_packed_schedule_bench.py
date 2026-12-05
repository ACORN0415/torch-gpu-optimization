"""Compare two output schedules using the same packed weights and split reducer."""

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess

import torch
import triton

from torch_gpu_optimization._paths import REPO_ROOT
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.linear.benchmarks.linear_ieee_bench import DTYPES
from torch_gpu_optimization.linear.linear_ieee import (
    _ieee_packed_partials, _ieee_partials, _sum_partials_in_order, pack_linear_ieee_weight,
)
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


METHODS = ("single-row", "tiled")


def size_arg(value):
    try:
        n, k = (int(dim) for dim in value.lower().split("x"))
        if min(n, k) < 1:
            raise ValueError
        return n, k
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected positive NxK sizes") from error


def bind(a, weight, span, name):
    m, k = a.shape
    n = weight.shape[0]
    splits = triton.cdiv(k, span)
    output = a.new_empty((m, n), dtype=torch.float32)
    partials = a.new_empty((splits, m, n), dtype=torch.float32) if splits > 1 else output
    inputs = (a, weight, partials, m, n, k, a.stride(0), weight.stride(1))
    if name == "single-row":
        grid = (triton.cdiv(n, 128), m, splits)
        launch = partial(_ieee_packed_partials[grid], *inputs, span, 128, 16, False, num_warps=4)
    else:
        grid = (triton.cdiv(m, 16), triton.cdiv(n, 32), splits)
        launch = partial(_ieee_partials[grid], *inputs, 16, 32, 16, span,
                         PACKED_WEIGHT=True, num_warps=4, num_stages=1)

    def run():
        launch()
        if splits > 1:
            _sum_partials_in_order[(triton.cdiv(m * n, 128),)](
                partials, output, m * n, splits, 128, num_warps=4,
            )
        return output

    return run, grid[0] * grid[1] * grid[2]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=size_arg, default=((257, 513), (2048, 2051), (4096, 4096)))
    parser.add_argument("--batches", nargs="+", type=int, default=(1, 2, 4, 7, 8, 9, 12, 16, 17))
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=tuple(DTYPES))
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--split-k", type=int, choices=(128, 256, 512, 1024, 2048), default=512)
    parser.add_argument("--order-seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=METHODS)
    args = parser.parse_args()
    if min(*args.batches, args.rounds, args.calls) < 1:
        parser.error("batch sizes and timing repeats must be positive")
    if max(*args.batches, *(triton.cdiv(n, 32) for n, _ in args.sizes),
           *(triton.cdiv(k, args.split_k) for _, k in args.sizes)) > 65_535:
        parser.error("axis exceeds the three-dimensional profiling grid")
    if (args.out is None) == (args.profile is None):
        parser.error("choose output CSV or a profiling method")
    if args.profile and any(len(x) != 1 for x in (args.sizes, args.batches, args.dtypes, args.seeds)):
        parser.error("profiling uses one size, batch, dtype and seed")

    torch.set_num_threads(2)
    records = []
    for n, k in args.sizes:
        for dtype in args.dtypes:
            for seed in args.seeds:
                generator = torch.Generator().manual_seed(seed)
                full = (torch.randn((max(args.batches), k), generator=generator) * k**-0.5).cuda()
                weight = pack_linear_ieee_weight(torch.randn((n, k), generator=generator).to(
                    device="cuda", dtype=DTYPES[dtype],
                ))
                for m in args.batches:
                    methods = {name: bind(full[:m], weight, args.split_k, name) for name in METHODS}
                    outputs = {name: run() for name, (run, _) in methods.items()}
                    torch.testing.assert_close(outputs["single-row"].view(torch.int32),
                                               outputs["tiled"].view(torch.int32), atol=0, rtol=0)
                    torch.cuda.synchronize()
                    if args.profile:
                        profile(methods[args.profile][0], True)
                        return
                    graphs = {name: capture(partial(repeat, run, args.calls))[0]
                              for name, (run, _) in methods.items()}
                    order = list(METHODS)
                    random_order = random.Random(seed + args.order_seed)
                    samples = {name: [] for name in METHODS}
                    for _ in range(args.rounds):
                        random_order.shuffle(order)
                        for name in order:
                            samples[name].append(timed_replay(graphs[name], args.calls))
                    for name, series in samples.items():
                        records.append(dict(m=m, n=n, k=k, dtype=dtype, seed=seed, split_k=args.split_k,
                                            method=name, producer_ctas=methods[name][1],
                                            graph_us=median(series), rounds_us=" ".join(f"{x:.5f}" for x in series)))
                print(f"{n}x{k} {dtype} seed={seed}: matched across {len(args.batches)} batches", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    sources = (Path(__file__).resolve(), Path(__file__).resolve().parents[1] / "linear_ieee.py")
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO_ROOT).strip(),
        source_sha256={str(source.relative_to(REPO_ROOT)): hashlib.sha256(source.read_bytes()).hexdigest()
                       for source in sources},
        torch=str(torch.__version__), triton=triton.__version__, gpu=torch.cuda.get_device_name(),
        compute_capability=torch.cuda.get_device_capability(), sizes=args.sizes, batches=args.batches,
        dtypes=args.dtypes, seeds=args.seeds, split_k=args.split_k, order_seed=args.order_seed,
        rounds=args.rounds, calls=args.calls,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
