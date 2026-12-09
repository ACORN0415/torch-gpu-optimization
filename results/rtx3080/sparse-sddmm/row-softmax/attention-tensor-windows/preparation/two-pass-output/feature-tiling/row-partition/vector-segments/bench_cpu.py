"""Compare exact CSR segment metadata and time preparation against the old loop."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch

from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm import make_segment_plan


def old_plan(offsets, size, *, long_rows_only):
    bounds = offsets.tolist()
    if bounds[0] != 0 or any(right < left for left, right in zip(bounds, bounds[1:])):
        raise ValueError("Expected nondecreasing CSR offsets starting at zero")
    plan = []
    for row, (left, right) in enumerate(zip(bounds, bounds[1:])):
        if long_rows_only and right - left <= size:
            plan.append((row, -1))
        else:
            plan.extend((row, start) for start in range(left, right, size))
    return torch.tensor(plan, dtype=torch.int32).reshape(-1, 2)


def check_properties():
    rng = random.Random(3)
    count = 0
    for rows in (0, 1, 7, 31, 257):
        for _ in range(12):
            degrees = [rng.choice((0, 1, 2, 15, 16, 17, 256, 513)) for _ in range(rows)]
            offsets = torch.tensor((0, *degrees), dtype=torch.int32).cumsum(0, dtype=torch.int32)
            strided = torch.empty(2 * offsets.numel(), dtype=torch.int32)[::2]
            strided.copy_(offsets)
            for source in (offsets, strided, (-offsets)._neg_view()):
                for size in (1, 16, 32, 64, 2**63 + 1):
                    for long_only in (False, True):
                        assert torch.equal(make_segment_plan(source, size, long_rows_only=long_only),
                                           old_plan(source, size, long_rows_only=long_only))
                        count += 1
    offsets = torch.tensor([0, 2**31 - 1], dtype=torch.int32)
    for size in (2**30, 2**63 + 1):
        for long_only in (False, True):
            assert torch.equal(make_segment_plan(offsets, size, long_rows_only=long_only),
                               old_plan(offsets, size, long_rows_only=long_only))
            count += 1
    for invalid in ([1, 2], [0, 4, 2]):
        try:
            make_segment_plan(torch.tensor(invalid, dtype=torch.int32), 16)
        except ValueError:
            continue
        raise AssertionError("Accepted invalid CSR offsets")
    print(f"{count} exact segment plans and two invalid offset checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    check_properties()
    matrices = {}
    for name in ("wiki-Vote.txt.gz", "ca-AstroPh.txt.gz", "cage12.tar.gz"):
        matrices[name] = load_matrix(args.matrix_dir / name)[0]
    matrices["tiny"] = torch.tensor([0, 0, 8, 9, 17, 35, 35], dtype=torch.int32)
    rng = random.Random(11)
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("matrix", "size", "long_rows_only", "segments", "old_us", "vectorized_us", "speedup"))
        for name, offsets in matrices.items():
            for size in (16, 64):
                for long_only in (False, True):
                    expected = old_plan(offsets, size, long_rows_only=long_only)
                    assert torch.equal(make_segment_plan(offsets, size, long_rows_only=long_only), expected)
                    timings = {old_plan: [], make_segment_plan: []}
                    for _ in range(9):
                        for function in rng.sample(list(timings), 2):
                            start = perf_counter()
                            function(offsets, size, long_rows_only=long_only)
                            timings[function].append((perf_counter() - start) * 1e6)
                    old, new = (median(timings[function]) for function in (old_plan, make_segment_plan))
                    writer.writerow((name, size, int(long_only), expected.shape[0],
                                     round(old, 3), round(new, 3), round(old / new, 3)))


if __name__ == "__main__":
    main()
