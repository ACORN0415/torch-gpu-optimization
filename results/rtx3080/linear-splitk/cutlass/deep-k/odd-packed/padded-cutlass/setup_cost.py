"""Measure synchronized preparation of the fastest timed compact-output plans."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns

import torch

from torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench import CUTLASS_METHODS, DEEP_K_CUTLASS, Cutlass
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import PaddedOperands, PREPARED_SPLITS, SHAPES
from torch_gpu_optimization.linear.linear_splitk import prepare_deep_splitk


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.results.glob("seed-*.csv"))
    if len(files) != 3:
        parser.error("--results must contain the three seed CSVs")
    samples = defaultdict(lambda: defaultdict(list))
    for path in files:
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                if row["method"].endswith("-compact"):
                    shape = tuple(int(row[axis]) for axis in "mnk")
                    samples[shape][row["method"]].extend(map(float, row["rounds_us"].split()))

    candidates = {name: (method, 4) for method, name in enumerate(CUTLASS_METHODS)}
    candidates.update(DEEP_K_CUTLASS)
    cutlass = Cutlass(args.library)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("m", "n", "k", "method", "batch", "setup_us"))
    torch.manual_seed(91)
    for shape, triton_splits in zip(SHAPES, PREPARED_SPLITS):
        m, n, k = shape
        a, w = (torch.randn((rows, k), device="cuda", dtype=torch.float16) for rows in (m, n))
        out = a.new_empty((m, n))
        methods = samples[shape]
        winner = min(methods, key=lambda name: median(methods[name]))
        native_name, alignment, _ = winner.rsplit("-", 2)
        method, splits = candidates[native_name]
        alignment = int(alignment[1:])
        for batch in range(-3, 21):
            # Alternate the preparation order and leave plan teardown outside the timer.
            ordered = ("triton-prepared", winner) if batch % 2 == 0 else (winner, "triton-prepared")
            for name in ordered:
                torch.cuda.synchronize()
                start = perf_counter_ns()
                if name == winner:
                    operands = PaddedOperands(a, w, alignment)
                    plan, status = cutlass.create(method, operands.activation, operands.weight,
                                                  operands.output, splits)
                    if status:
                        raise RuntimeError(f"{name} initialization failed with status {status}")
                else:
                    binding = prepare_deep_splitk(a, w, splits=triton_splits, out=out)
                torch.cuda.synchronize()
                elapsed = (perf_counter_ns() - start) / 1000
                if name == winner:
                    cutlass.lib.destroy_plan(plan)
                    del operands
                else:
                    del binding
                if batch >= 0:
                    writer.writerow((m, n, k, name, batch, f"{elapsed:.3f}"))


if __name__ == "__main__":
    main()
