"""Benchmark dropping empty Split-K work while preserving the reduction width."""

import argparse
import csv
import random
import statistics

import torch

from linear_splitk import linear_splitk
from sparse_weight_residual_tune import capture, measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--profile", choices=("full", "compact"))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select exactly one of --out and --profile")
    torch.manual_seed(args.seed)
    order = random.Random(args.seed)
    rows = []
    cases = ((65, 2049, 65, 64),) if args.profile else (
        (65, 2049, 65, 64), (129, 1025, 257, 16), (129, 1025, 2049, 64), (129, 1025, 2048, 64),
    )
    for m, n, k, splits in cases:
        a, w = (torch.randn(r, k, device="cuda", dtype=torch.float16) for r in (m, n))
        out = a.new_empty((m, n))

        def run(compact):
            return linear_splitk(a, w, tile_m=32, group_m=4, splits=splits,
                                 compact_splits=compact, out=out)

        controls = {"full": lambda: run(False), "compact": lambda: run(True)}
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
        for name, call in controls.items():
            torch.testing.assert_close(call(), expected, rtol=0, atol=0)
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            call()
            torch.cuda.synchronize()
            peaks[name] = torch.cuda.max_memory_allocated() - before
            graphs[name], _ = capture(call)

        a.neg_()
        for graph in graphs.values():
            graph.replay()
            torch.testing.assert_close(out, -expected, rtol=0, atol=0)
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
            allocated_splits = active if name == "compact" else splits
            rows.append(dict(m=m, n=n, k=k, seed=args.seed, mode=name, splits=splits,
                             allocated_splits=allocated_splits, workspace_bytes=allocated_splits*m*n*4,
                             incremental_peak_bytes=peaks[name], graph_us=statistics.median(times),
                             rounds_us=" ".join(f"{v:.5f}" for v in times)))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
