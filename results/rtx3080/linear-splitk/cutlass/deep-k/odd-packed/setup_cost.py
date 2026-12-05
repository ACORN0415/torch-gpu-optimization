"""Measure synchronized preparation of the selected odd-K plans."""
import csv
from time import perf_counter_ns
import sys

import torch

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_bench import SHAPES
from torch_gpu_optimization.linear.linear_splitk import prepare_deep_splitk


@torch.inference_mode()
def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("m", "n", "k", "splits", "batch", "setup_us"))
    torch.manual_seed(91)
    for (m, n, k), splits in zip(SHAPES, (32, 64, 16, 8)):
        a, w = (torch.randn((rows, k), device="cuda", dtype=torch.float16) for rows in (m, n))
        out = a.new_empty((m, n))
        for batch in range(-3, 21):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            plan = prepare_deep_splitk(a, w, splits=splits, out=out)
            torch.cuda.synchronize()
            elapsed = (perf_counter_ns() - start) / 1000
            del plan
            if batch >= 0:
                writer.writerow((m, n, k, splits, batch, f"{elapsed:.3f}"))


if __name__ == "__main__":
    main()
