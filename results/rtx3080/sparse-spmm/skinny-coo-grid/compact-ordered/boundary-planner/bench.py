"""Measure CPU planning from CSR row and chunk boundaries."""

import argparse
import csv
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import sys
import tracemalloc

import numpy as np
import torch

from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm_edge_grid import make_edge_grid_spmm_rows


def load_control(path):
    spec = spec_from_file_location("edge_grid_planner_control", path)
    module = module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.make_edge_grid_spmm_rows


def offsets_from_degrees(degrees):
    return torch.from_numpy(np.cumsum(np.r_[0, degrees], dtype=np.int32))


def fixture(path):
    if path == "uniform-95":
        return offsets_from_degrees(np.full(4096, 205, dtype=np.int32))
    if path == "singletons":
        return offsets_from_degrees(np.ones(131072, dtype=np.int32))
    if path == "short-uniform":
        return offsets_from_degrees(np.resize(np.arange(1, 5, dtype=np.int32), 131072))
    if path == "single-long":
        return offsets_from_degrees(np.array([0, 1 << 20, 0], dtype=np.int32))
    return load_matrix(Path(path))[0]


def verify_equal(baseline, candidate):
    assert baseline[5:] == candidate[5:]
    for before, after in zip(baseline[:5], candidate[:5], strict=True):
        assert before.dtype == after.dtype and before.shape == after.shape
        assert torch.equal(before, after), (before, after)


def verify_varied_offsets(methods):
    rng = np.random.default_rng(1199)
    cases = [[0], [0, 0, 0], [0, 1, 0, 129, 0, 254, 1], [128, 256, 512], [1] * 258, [997]]
    for count, largest, sparsity in product((1, 128, 257, 4000), (1, 17, 511), (0.0, 0.25, 0.95)):
        degrees = rng.integers(1, largest + 1, count, dtype=np.int32)
        degrees[rng.random(count) < sparsity] = 0
        cases.append(degrees)
    checked = 0
    for degrees, block, compressed in product(cases, (128, 256), (False, True)):
        offsets = offsets_from_degrees(degrees)
        verify_equal(*(method(offsets, block=block, compress_empty_rows=compressed) for method in methods))
        checked += 1
    print(f"{checked} generated layouts matched exactly")


def traced_peak(method, offsets, block, compressed):
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        plan = method(offsets, block=block, compress_empty_rows=compressed)
        peak = tracemalloc.get_traced_memory()[1] - start
        plan_bytes = sum(tensor.nbytes for tensor in plan[:5])
    finally:
        tracemalloc.stop()
    return peak, plan_bytes


def benchmark(methods, name, offsets, block, compressed, rounds):
    sizes, residency = zip(*(traced_peak(method, offsets, block, compressed) for method in methods), strict=True)
    assert residency[0] == residency[1]
    samples = [[], []]
    for repeat in range(rounds):
        for index in (repeat % 2, 1 - repeat % 2):
            start = perf_counter_ns()
            plan = methods[index](offsets, block=block, compress_empty_rows=compressed)
            samples[index].append((perf_counter_ns() - start) / 1000)
            del plan
    return dict(matrix=name, rows=offsets.numel() - 1, nnz=int(offsets[-1]), block=block, compress_empty=int(compressed),
                plan_bytes=residency[0], old_peak_bytes=sizes[0], new_peak_bytes=sizes[1],
                old_us=round(median(samples[0]), 5), new_us=round(median(samples[1]), 5),
                old_samples_us=" ".join(f"{value:.5f}" for value in samples[0]),
                new_samples_us=" ".join(f"{value:.5f}" for value in samples[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--fixtures", nargs="+", required=True)
    parser.add_argument("--rounds", type=int, default=21)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    methods = load_control(args.baseline), make_edge_grid_spmm_rows
    verify_varied_offsets(methods)
    rows = []
    for name in args.fixtures:
        offsets = fixture(name)
        for block, compressed in product((128, 256), (False, True)):
            verify_equal(*(method(offsets, block=block, compress_empty_rows=compressed) for method in methods))
            rows.append(benchmark(methods, Path(name).name, offsets, block, compressed, args.rounds))
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
