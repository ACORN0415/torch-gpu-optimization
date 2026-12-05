"""Compare fixed and quotient/remainder Split-K with the same storage."""

import argparse
import csv
from functools import partial
import random
from statistics import median
import sys

import torch

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import PREPARED_SPLITS, SHAPES
from torch_gpu_optimization.linear.linear_splitk import linear_splitk, pack_linear_rows
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--profile", choices=("chunked", "balanced"))
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if not args.profile:
        writer.writerow(("m", "n", "k", "seed", "splits", "balanced", "active", "graph_us", "rounds_us"))
    for (m, n, k), splits in zip(SHAPES, PREPARED_SPLITS):
        a, w = (torch.randn((size, k), device="cuda", dtype=torch.float16) for size in (m, n))
        out = a.new_empty((m, n))
        ref = (a.double() @ w.double().T).half()
        packed = pack_linear_rows(w)
        blocks = (k + 63) // 64
        chunk = (blocks + splits - 1) // splits
        active = [(blocks + chunk - 1) // chunk, min(blocks, splits)]
        storage = a.new_empty((splits, m, n), dtype=torch.float32)
        graphs = []
        for balanced in (False, True):
            run = partial(linear_splitk, a, packed, out=out, tile_n=32, tile_k=64, splits=splits,
                          full_k=True, balanced_splits=balanced, compact_splits=True,
                          workspace=storage[:active[balanced]])
            out.fill_(float("nan"))
            torch.testing.assert_close(run(), ref, atol=0.125, rtol=0.002)
            graph, _ = capture(run)
            graphs.append(graph)
        a.neg_()
        for graph in graphs:
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, -ref, atol=0.125, rtol=0.002)
            for _ in range(10):
                graph.replay()
        torch.cuda.synchronize()
        if args.profile:
            graph = graphs[args.profile == "balanced"]
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for _ in range(32):
                    graph.replay()
                torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()
            return
        values = [[], []]
        for _ in range(15):
            order = [0, 1]
            rng.shuffle(order)
            for i in order:
                values[i].append(measure(graphs[i]))
        for i, times in enumerate(values):
            writer.writerow((m, n, k, args.seed, splits, i, active[i], median(times),
                             " ".join(f"{value:.5f}" for value in times)))


if __name__ == "__main__":
    main()
