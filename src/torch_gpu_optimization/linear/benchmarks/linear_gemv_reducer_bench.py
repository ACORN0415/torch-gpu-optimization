"""Measure SIMT GEMV empty-split compaction and reduction block width."""

import argparse
import csv
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.linear_gemv_split import prepare_gemv_split
from torch_gpu_optimization.linear.linear_splitk import _active_split_count, pack_linear_rows
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


# Output columns, K, requested splits, weight rows per CTA, K tile, loop stages.
SHAPES = (
    (32, 196608, 8, 2, 512, 4), (63, 131075, 8, 1, 1024, None),
    (191, 65539, 64, 1, 1024, None), (63, 8195, 64, 2, 512, 4),
    (257, 4099, 128, 1, 256, None), (4096, 4096, 8, 2, 512, None),
    (67, 65, 128, 2, 128, 4),
)
HOLDOUT = ((48, 163843, 8, 2, 512, 4), (112, 90115, 16, 1, 1024, None),
           (129, 1027, 64, 1, 256, None), (1024, 2049, 32, 2, 512, None),
           (31, 251, 64, 1, 256, 4))
CONFIGS = {
    f"{'compact' if compact else 'full'}-b{block}": (compact, block)
    for compact in (False, True)
    for block in (16, 32, 64, 256)
}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def repeat(run, count):
    for _ in range(count - 1):
        run()
    return run()


def timed_replay(graph, calls):
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    replays = 50 if calls == 1 else 2
    first.record()
    for _ in range(replays):
        graph.replay()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) * 1000 / (replays * calls)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--case", type=int)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--calls-per-graph", type=int, choices=(1, 32), default=32)
    parser.add_argument("--out")
    parser.add_argument("--profile", choices=tuple(CONFIGS))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or (args.profile and args.case is None):
        parser.error("select --out or --case with --profile")
    shapes = HOLDOUT if args.holdout else SHAPES
    if args.case is not None and not 0 <= args.case < len(shapes):
        parser.error("--case is out of range for this shape set")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dtype = DTYPES[args.dtype]
    tolerance = dict(atol=0.125, rtol=0.004 if dtype == torch.float16 else 0.008)
    rows = []
    cases = range(len(shapes)) if args.case is None else (args.case,)
    for case in cases:
        n, k, splits, tile, block_k, stages = shapes[case]
        a, w = (torch.randn((size, k), device="cuda", dtype=dtype) for size in (1, n))
        packed = pack_linear_rows(w)
        out = a.new_empty((1, n))
        active = _active_split_count(k, block_k, splits)
        calls = {"torch": lambda: torch.mm(a, w.T, out=out)}
        for name, (compact, block) in CONFIGS.items():
            calls[name] = prepare_gemv_split(a, packed, splits=splits, rows_per_cta=tile, block_k=block_k,
                                            num_warps=4, fast_bulk=True, loop_stages=stages,
                                            compact_splits=compact, reduction_block=block, out=out)
        if args.profile:
            run = calls[args.profile]
            run()
            torch.cuda.synchronize()
            profile(run, True)
            return
        ref = (a.double() @ w.double().T).to(dtype)
        graphs = {}
        errors = {}
        for name, run in calls.items():
            out.fill_(float("nan"))
            run()
            torch.testing.assert_close(out, ref, **tolerance)
            errors[name] = (out.float() - ref.float()).abs().max().item()
            graphs[name], _ = capture(lambda: repeat(run, args.calls_per_graph))
        a.neg_()
        for graph in graphs.values():
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, -ref, **tolerance)
            for _ in range(10 if args.calls_per_graph == 1 else 2):
                graph.replay()
        torch.cuda.synchronize()
        names = list(calls)
        samples = {name: [] for name in names}
        for _ in range(11):
            rng.shuffle(names)
            for name in names:
                samples[name].append(timed_replay(graphs[name], args.calls_per_graph))
        for name, times in samples.items():
            stored = active if name.startswith("compact") else splits
            rows.append(dict(n=n, k=k, seed=args.seed, dtype=args.dtype, method=name,
                             calls_per_graph=args.calls_per_graph,
                             requested_splits=splits, nonempty_splits=active,
                             workspace_bytes="" if name == "torch" else 4 * n * stored if stored > 1 else 0,
                             max_abs_from_fp64=errors[name], graph_us=median(times),
                             rounds_us=" ".join(f"{t:.5f}" for t in times)))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
