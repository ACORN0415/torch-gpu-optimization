"""Benchmark dropping empty Split-K work while preserving the reduction width."""

import argparse
import csv
import random
import statistics

import torch

from torch_gpu_optimization.linear.linear_splitk import linear_splitk
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--profile", choices=("full", "compact", "balanced", "single", "narrow"))
    parser.add_argument("--balanced-sweep", action="store_true")
    parser.add_argument("--profile-uneven", action="store_true")
    parser.add_argument("--single-sweep", action="store_true")
    parser.add_argument("--narrow-sweep", action="store_true")
    args = parser.parse_args()
    if sum((args.single_sweep, args.balanced_sweep, args.narrow_sweep)) > 1:
        parser.error("select one sweep at a time")
    if (args.out is None) == (args.profile is None):
        parser.error("select exactly one of --out and --profile")
    torch.manual_seed(args.seed)
    order = random.Random(args.seed)
    rows = []
    profile_case = (129, 1025, 2049, 64) if args.profile_uneven else (65, 2049, 65, 64)
    if args.single_sweep or args.profile == "single":
        profile_case = (129, 1025, 31, 16)
    cases = (profile_case,) if args.profile else (
        (65, 2049, 65, 64), (129, 1025, 257, 16), (129, 1025, 2049, 64), (129, 1025, 2048, 64),
    )
    if args.single_sweep and not args.profile:
        cases = ((65, 2049, 17, 64), (129, 1025, 31, 16),
                 (129, 1025, 32, 16), (129, 1025, 33, 16))
    if args.balanced_sweep and not args.profile:
        cases += ((65, 129, 513, 16), (129, 1025, 960, 8))
    if args.narrow_sweep and not args.profile:
        cases += ((129, 1025, 993, 64), (129, 1025, 1025, 64))
    for m, n, k, splits in cases:
        a, w = (torch.randn(r, k, device="cuda", dtype=torch.float16) for r in (m, n))
        out = a.new_empty((m, n))

        def run(compact, balanced=False, direct=False, narrow=False):
            return linear_splitk(a, w, tile_m=32, group_m=4, splits=splits,
                                 compact_splits=compact, balanced_splits=balanced,
                                 direct_single_split=direct, narrow_reduce=narrow, out=out)

        controls = {"full": lambda: run(False), "compact": lambda: run(True)}
        if args.balanced_sweep or args.profile == "balanced":
            controls["balanced"] = lambda: run(True, True)
        if args.single_sweep or args.profile == "single":
            controls["single"] = lambda: run(True, direct=True)
            controls["unsplit"] = lambda: linear_splitk(a, w, tile_m=32, group_m=4, out=out)
        if args.narrow_sweep or args.profile == "narrow":
            controls["narrow"] = lambda: run(True, narrow=True)
        if args.profile:
            call = controls[args.profile]
            call()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for _ in range(32):
                    call()
                torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()
            return

        expected = run(False).clone()
        reference = (a.double() @ w.double().T).half()
        torch.testing.assert_close(expected, reference, rtol=.002, atol=.125)
        graphs = {}
        peaks = {}
        results = {}
        for name, call in controls.items():
            result = call()
            if name in ("balanced", "unsplit", "narrow"):
                torch.testing.assert_close(result, reference, rtol=.002, atol=.125)
            else:
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
            results[name] = result.clone()
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            call()
            torch.cuda.synchronize()
            peaks[name] = torch.cuda.max_memory_allocated() - before
            graphs[name], _ = capture(call)

        a.neg_()
        for name, graph in graphs.items():
            graph.replay()
            torch.testing.assert_close(out, -results[name], rtol=0, atol=0)
            for _ in range(10):
                graph.replay()
        torch.cuda.synchronize()
        timings = {name: [] for name in graphs}
        names = list(graphs)
        for _ in range(9):
            order.shuffle(names)
            for name in names:
                timings[name].append(measure(graphs[name]))
        blocks = (k + 31) // 32
        chunk = (blocks + splits - 1) // splits
        active = (blocks + chunk - 1) // chunk
        for name, times in timings.items():
            allocated_splits = {"compact": active, "balanced": min(blocks, splits), "full": splits,
                                "single": 0 if blocks == 1 else active, "unsplit": 0, "narrow": active}[name]
            reduce_width = (1 << (active - 1).bit_length() if name == "narrow" else splits)
            if name == "unsplit" or (name == "single" and blocks == 1):
                reduce_width = 0
            rows.append(dict(m=m, n=n, k=k, seed=args.seed, mode=name, splits=splits,
                             reduce_width=reduce_width,
                             allocated_splits=allocated_splits, workspace_bytes=allocated_splits*m*n*4,
                             max_abs_from_full=(results[name].float()-expected.float()).abs().max().item(),
                             incremental_peak_bytes=peaks[name], graph_us=statistics.median(times),
                             rounds_us=" ".join(f"{v:.5f}" for v in times)))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
