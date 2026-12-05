"""Measure fixed-weight packing and changing-activation copies for odd-K GEMM."""

import argparse
import csv
import random
import statistics
from time import perf_counter_ns

import torch

from torch_gpu_optimization.linear.linear_splitk import linear_splitk, pack_linear_rows
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


def pack_wall(weight):
    times = []
    for _ in range(11):
        torch.cuda.synchronize()
        start = perf_counter_ns()
        result = pack_linear_rows(weight)
        torch.cuda.synchronize()
        times.append((perf_counter_ns() - start) / 1000)
        del result
    return statistics.median(times)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--profile", choices=("cached-both", "copy-input", "pack-weight"))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select exactly one of --out and --profile")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    order = random.Random(args.seed)
    rows = []
    cases = ((65, 2049, 1025),) if args.profile else ((65, 2049, 1025), (129, 4096, 2049))
    for m, n, k in cases:
        a, w = (torch.randn(r, k, device="cuda", dtype=torch.float16) for r in (m, n))
        packed_w = pack_linear_rows(w)
        packed_a = pack_linear_rows(a)
        scratch = pack_linear_rows(a)
        out = a.new_empty((m, n))
        tile_m = 32 if m == 65 else 64
        weight_tile_k = 128 if m == 65 else 64

        def gemm(left, right, tile_k):
            return linear_splitk(left, right, tile_m=tile_m, tile_k=tile_k,
                                 group_m=4, full_k=True, out=out)

        methods = {
            "torch": lambda: torch.mm(a, w.T, out=out),
            "original": lambda: gemm(a, w, 32),
            "original-weight-tile": lambda: gemm(a, w, weight_tile_k),
            "cached-weight": lambda: gemm(a, packed_w, weight_tile_k),
            "cached-both": lambda: gemm(packed_a, packed_w, 32),
            "copy-input": lambda: gemm(scratch.copy_(a), packed_w, 32),
            "pack-weight": lambda: gemm(a, pack_linear_rows(w), weight_tile_k),
        }
        if args.profile:
            run = methods[args.profile]
            run()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for _ in range(32):
                    run()
                torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()
            return
        expected = (a.double() @ w.double().T).half()
        graphs = {}
        for name, run in methods.items():
            torch.testing.assert_close(run(), expected, atol=.125, rtol=.002)
            graphs[name], _ = capture(run)
        a.neg_()
        packed_a.neg_()
        for name, graph in graphs.items():
            graph.replay()
            torch.testing.assert_close(out, -expected, atol=.125, rtol=.002)
            for _ in range(10):
                graph.replay()
        torch.cuda.synchronize()

        names = list(methods)
        samples = {name: [] for name in names}
        for _ in range(9):
            order.shuffle(names)
            for name in names:
                samples[name].append(measure(graphs[name]))
        wall = pack_wall(w)
        for name, times in samples.items():
            rows.append(dict(m=m, n=n, k=k, seed=args.seed, method=name,
                             graph_us=statistics.median(times),
                             pack_wall_us=wall, weight_bytes=w.untyped_storage().nbytes(),
                             packed_weight_bytes=packed_w.untyped_storage().nbytes(),
                             packed_input_bytes=packed_a.untyped_storage().nbytes(),
                             batches_us=" ".join(f"{v:.5f}" for v in times)))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
