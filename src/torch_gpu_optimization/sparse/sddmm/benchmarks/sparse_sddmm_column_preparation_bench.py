"""Compare direct SDDMM bitmap plan construction with explicit-map conversion."""

import argparse
import csv
from functools import partial
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns
import tracemalloc

import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import (
    compact_column_bitmap_mapping, make_hybrid_plan,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


def tracked_peak(build):
    tracemalloc.start()
    try:
        plan = build()
        return plan, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def compare(build, rounds, rng):
    routes = {
        "explicit_then_compact": lambda: compact_column_bitmap_mapping(build()),
        "direct": partial(build, column_bitmap=True),
    }
    expected, expected_peak = tracked_peak(routes["explicit_then_compact"])
    direct, direct_peak = tracked_peak(routes["direct"])
    for actual, prior in zip(direct[2:], expected[2:]):
        torch.testing.assert_close(actual, prior, rtol=0, atol=0)
    order = list(routes)
    samples = {name: [] for name in order}
    for _ in range(rounds):
        rng.shuffle(order)
        for name in order:
            before = perf_counter_ns()
            result = routes[name]()
            samples[name].append((perf_counter_ns() - before) / 1e3)
            del result
    return direct, expected_peak, direct_peak, samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", nargs="+", type=Path, required=True)
    parser.add_argument("--minimums", nargs="+", type=int, default=(64, 96, 128))
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("expected at least one measurement round")
    torch.set_num_threads(2)
    rng = random.Random(47)
    rows = []
    for path in args.matrices:
        offsets, cols, _, shape = load_matrix(path)
        for minimum in args.minimums:
            for panels in (False, True):
                build = partial(make_hybrid_plan, offsets, cols, shape, minimum=minimum, panel_columns=panels,
                                tail_order="csr", compact_tail=True, tail_row_segment_size=16,
                                tail_row_min_run=8, compact_segment_destinations=True)
                plan, old_peak, direct_peak, samples = compare(build, args.rounds, rng)
                layout = ("bitmap" if plan.mapping.dtype == torch.int64
                          else "mixed" if plan.map_offsets is not None
                          else "affine" if plan.mapping.shape[1] == 16 else "explicit")
                for method, peak in (("explicit_then_compact", old_peak), ("direct", direct_peak)):
                    times = samples[method]
                    rows.append(dict(matrix=path.name, minimum=minimum, panel_columns=panels, tiles=len(plan.blocks),
                                     tile_edges=plan.nnz - plan.tail_cols.numel(), layout=layout, method=method,
                                     plan_bytes=plan.nbytes, traced_peak_bytes=peak, median_us=median(times),
                                     rounds_us=" ".join(f"{sample:.3f}" for sample in times)))
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
