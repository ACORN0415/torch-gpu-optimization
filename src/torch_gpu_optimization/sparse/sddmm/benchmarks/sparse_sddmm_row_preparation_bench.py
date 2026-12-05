"""Time unchanged SDDMM row-order decisions with and without exact pruning."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter_ns
from types import ModuleType

import numpy as np
from scipy import sparse
import scipy
import torch

from torch_gpu_optimization._paths import REPO_ROOT
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import orders
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_row_order import make_adaptive_sddmm_row_order
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


BASELINE = "c6297f9"
SOURCE = "src/torch_gpu_optimization/sparse/sddmm/sparse_sddmm_row_order.py"
SYNTHETIC = ("no-overlap", "dense")


def historical_planner():
    revision = subprocess.check_output(["git", "rev-parse", BASELINE], cwd=REPO_ROOT, text=True).strip()
    code = subprocess.check_output(["git", "show", f"{revision}:{SOURCE}"], cwd=REPO_ROOT)
    module = ModuleType("_baseline_sddmm_row_order")
    exec(compile(code, f"{revision}:{SOURCE}", "exec"), vars(module))
    return revision, module.make_adaptive_sddmm_row_order


def csr_fixture(name, directory):
    if name not in SYNTHETIC:
        offsets, columns, _, shape = load_matrix(directory / name)
        return offsets, columns, shape
    rows = 4096
    width = rows * 16 if name == "no-overlap" else 128
    if name == "no-overlap":
        indices = torch.arange(width, dtype=torch.int32)
        offsets = torch.arange(0, width + 1, 16, dtype=torch.int32)
    else:
        indices = torch.arange(width, dtype=torch.int32).repeat(rows)
        offsets = torch.arange(0, rows * width + 1, width, dtype=torch.int32)
    return offsets, indices, (rows, width)


def check_equal(reference, candidate):
    if candidate[1:] != reference[1:] or not torch.equal(candidate.row_order, reference.row_order):
        raise AssertionError("Pruning changed the row order, band counts, or proxy score")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixtures", nargs="+", default=(
        "bcsstk17.tar.gz", "email-Eu-core.txt.gz", "wiki-Vote.txt.gz", "ca-GrQc.txt.gz", "cage12.tar.gz", *SYNTHETIC,
    ))
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeat count required")
    torch.set_num_threads(1)
    baseline, historical = historical_planner()
    methods = (historical, make_adaptive_sddmm_row_order)
    records, inputs = [], {}
    for name in args.fixtures:
        offsets, columns, shape = csr_fixture(name, args.matrix_dir)
        starts = [("natural", None)]
        if name not in SYNTHETIC:
            matrix = sparse.csr_matrix((np.ones(columns.numel(), dtype=np.int8), columns.numpy(), offsets.numpy()),
                                       shape=shape)
            starts.append(("rcm", orders(matrix)[0]))
            inputs[name] = hashlib.sha256((args.matrix_dir / name).read_bytes()).hexdigest()
        for start, order in starts:
            expected, candidate = (fn(offsets, columns, shape, initial_order=order) for fn in methods)
            check_equal(expected, candidate)
            samples = ([], [])
            for attempt in range(args.repeats):
                for index in (attempt % 2, 1 - attempt % 2):
                    before = perf_counter_ns()
                    result = methods[index](offsets, columns, shape, initial_order=order)
                    samples[index].append((perf_counter_ns() - before) / 1e6)
                    check_equal(expected, result)

            full_ms, pruned_ms = map(median, samples)
            records.append(dict(
                matrix=name, initial=start, rows=shape[0], cols=shape[1], nnz=columns.numel(),
                full_ms=full_ms, pruned_ms=pruned_ms, speedup=full_ms / pruned_ms,
                full_samples_ms=" ".join(f"{time:.6f}" for time in samples[0]),
                pruned_samples_ms=" ".join(f"{time:.6f}" for time in samples[1]),
                baseline_bands=expected.baseline_bands, exact_bands=expected.exact_bands,
                coarse_bands=expected.coarse_bands, initial_proxy=expected.baseline_proxy,
                final_proxy=expected.selected_proxy,
            ))
            print(name, start, f"{full_ms:.2f} to {pruned_ms:.2f} ms", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        baseline_commit=baseline,
        source_sha256={str(source.relative_to(REPO_ROOT)): hashlib.sha256(source.read_bytes()).hexdigest()
                       for source in (REPO_ROOT / SOURCE, Path(__file__).resolve())},
        input_sha256=inputs, python=platform.python_version(), torch=str(torch.__version__),
        numpy=np.__version__, scipy=scipy.__version__, threads=1, repeats=args.repeats,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
