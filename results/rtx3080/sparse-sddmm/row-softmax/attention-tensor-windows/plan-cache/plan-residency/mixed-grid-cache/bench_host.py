"""Time mixed grid geometry on the host without launching attention."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median
from timeit import repeat

from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    _mixed_grid_layout, make_attention_window_plan,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


ITERATIONS = 20_000
SCHEDULES = (("mixed", None, "front"), ("interleave", 128, "interleave"))


def measure(matrix, rng):
    off, cols, _, shape = load_matrix(matrix)
    plan = make_attention_window_plan(off, cols, shape, minimum=128, key_tile=128,
                                      adaptive_keys=True, compact_keys=True)
    for mode, threshold, placement in SCHEDULES:
        args = plan.buckets.bands, plan.starts.numel(), 32, threshold, placement
        assert _mixed_grid_layout(*args) == _mixed_grid_layout.__wrapped__(*args)
        candidates = [(_mixed_grid_layout, []), (_mixed_grid_layout.__wrapped__, [])]
        for _ in range(7):
            for index in rng.sample(range(2), 2):
                call, samples = candidates[index]
                samples.extend(repeat(lambda: call(*args), repeat=1, number=ITERATIONS))
        yield (matrix.name, mode, len(args[0]),
               *(round(median(samples) * 1e6 / ITERATIONS, 5) for _, samples in candidates))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    with args.out.open("w", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("matrix", "schedule", "bands", "cached_us", "uncached_us"))
        rng = random.Random(7)
        for matrix in args.matrices:
            writer.writerows(measure(matrix, rng))


if __name__ == "__main__":
    main()
