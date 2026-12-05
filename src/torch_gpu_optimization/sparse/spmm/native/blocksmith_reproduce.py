"""Reproduce the pinned BlockSmith FP16 driver and validate its packed CSR support."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from scipy import sparse
from scipy.io import mmwrite

from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


AUTHOR_COMMIT = "bf7348d0ba64b7b1eee8ac014a0ca4162b1d7717"
ROW_BLOCK = 8
METHODS = (
    "mma_kernel_base_transpose_fp16",
    "mma_kernel_base_transpose_map_f2_fp16",
    "mma_kernel_base_transpose_balance_fp16",
    "mma_kernel_base_transpose_map_f4_fp16",
    "mma_kernel_base_transpose_balance_f4_fp16",
)
TIMING = re.compile(r"Elapsed time: ([\d.]+) ms")


def digest(path):
    with path.open("rb") as stream:
        output = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            output.update(chunk)
    return output.hexdigest()


def canonical_matrix(source):
    offsets, columns, _, shape = load_matrix(source)
    # Pad with distinct empty row IDs, since the author's driver repeats the
    # final output index when its row-ID list lacks a full tile.
    m, k = shape
    padded = (m + ROW_BLOCK - 1) // ROW_BLOCK * ROW_BLOCK
    indptr = np.pad(offsets.numpy(), (0, padded - m), constant_values=columns.numel())
    data = np.ones(columns.numel(), dtype=np.float32)
    return sparse.csr_matrix((data, columns.numpy(), indptr), shape=(padded, k)), shape


def validate_packed(path, expected):
    with path.open() as stream:
        if stream.readline().strip() != "% block size:8x8":
            raise ValueError("Expected the author's 8-by-8 RC-BCSR layout")
        stream.readline()
        rows, cols, nnz, _, blocks = map(int, stream.readline().split())
        offsets, row_ids, col_ids = (np.fromstring(stream.readline(), sep=" ", dtype=np.int64) for _ in range(3))
        values = np.fromstring(stream.readline(), sep=" ", dtype=np.float32)
    m, k = expected.shape
    if ((rows, cols, nnz) != (m, k, expected.nnz) or blocks < 1
            or offsets.shape != (m // ROW_BLOCK + 1,) or offsets[0] != 0 or offsets[-1] != blocks
            or np.any(np.diff(offsets) < 0)
            or not np.array_equal(np.sort(row_ids), np.arange(m))
            or col_ids.shape != (blocks * ROW_BLOCK,) or col_ids.min() < 0 or col_ids.max() >= k
            or values.shape != (blocks * ROW_BLOCK**2,) or np.any((values != 0) & (values != 1))):
        raise ValueError("Malformed RC-BCSR shape, pointers, IDs or values")

    block_windows = np.repeat(np.arange(m // ROW_BLOCK), offsets[1:] - offsets[:-1])
    tiles, row_lanes, col_lanes = np.nonzero(values.reshape(blocks, ROW_BLOCK, ROW_BLOCK))
    recovered_rows = row_ids[block_windows[tiles] * ROW_BLOCK + row_lanes]
    recovered_cols = col_ids[tiles * ROW_BLOCK + col_lanes]
    recovered = sparse.csr_matrix(
        (np.ones(tiles.size, dtype=np.float32), (recovered_rows, recovered_cols)), shape=expected.shape,
    )
    if (not np.array_equal(recovered.indptr, expected.indptr)
            or not np.array_equal(recovered.indices, expected.indices) or not np.array_equal(recovered.data, expected.data)):
        raise ValueError("Author packing changed the original CSR support or weights")
    return blocks


def run(args, logfile, timeout):
    with logfile.open("w") as log:
        subprocess.run(args, check=True, timeout=timeout, stdout=log, stderr=subprocess.STDOUT,
                       env={**os.environ, "OMP_NUM_THREADS": "1"})
    return logfile.read_text()


def parse_driver(log):
    if "KERNEL_ERROR" in log:
        raise RuntimeError("Author driver reported a failed CUDA kernel")
    sections = re.split(r"--- Testing (\w+) ---", log)
    if tuple(sections[1::2]) != METHODS:
        raise ValueError("Expected all five FP16 driver kernels in their published order")
    for method, body in zip(sections[1::2], sections[2::2]):
        info = TIMING.search(body)
        if info is None:
            raise ValueError(f"Missing author event time for {method}")
        bad = re.search(r"Number of different elements: (\d+)", body)
        if bad is None and "Results Check Passed" not in body:
            raise ValueError(f"Missing author correctness result for {method}")
        yield method, float(info.group(1)), 0 if bad is None else int(bad.group(1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--fixtures", nargs="+", required=True)
    parser.add_argument("--widths", nargs="+", type=int, default=(32, 128))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1 or any(not 32 <= width <= 512 or width % 32 for width in args.widths):
        parser.error("require positive repetitions and widths in [32, 512] divisible by 32")
    checkout = args.checkout.resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=checkout, text=True).strip()
    if revision != AUTHOR_COMMIT:
        parser.error(f"expected author commit {AUTHOR_COMMIT}")
    preprocessor = checkout / "preprocess/programs/preprocess_main_cuda"
    driver = checkout / "build/spmm/tcspmm_fp16"
    if not all(path.is_file() and os.access(path, os.X_OK) for path in (preprocessor, driver)):
        parser.error("build the pinned CUDA preprocessor and FP16 driver first")

    args.out.mkdir(parents=True, exist_ok=True)
    records, fixtures = [], {}
    with TemporaryDirectory(prefix="blocksmith-") as temp:
        directory = Path(temp)
        for fixture in args.fixtures:
            source = args.matrix_dir / fixture
            label = source.name.split(".")[0]
            matrix, original_shape = canonical_matrix(source)
            input_path = directory / f"{label}.mtx"
            reordered = directory / f"{label}.reordered.mtx"
            packed = directory / f"{label}.rcbcsr.txt"
            mmwrite(input_path, matrix, symmetry="general", field="real")
            fixtures[fixture] = dict(original_shape=original_shape, shape=matrix.shape, nnz=matrix.nnz,
                                     source_sha256=digest(source), canonical_sha256=digest(input_path))
            start = perf_counter_ns()
            prep = run([preprocessor, input_path, reordered, "8", "0", "0.8", packed, directory / f"{label}.csv"],
                       args.out / f"{label}-preprocess.log", timeout=180)
            prep_wall_ms = (perf_counter_ns() - start) / 1e6
            blocks = validate_packed(packed, matrix)
            author_prep = re.search(r"\[ours_preprocess_ms\] total=([\d.]+)", prep)
            fixtures[fixture].update(blocks=blocks, packed_sha256=digest(packed), preprocess_wall_ms=prep_wall_ms,
                                     author_preprocess_ms=float(author_prep.group(1)) if author_prep else None)
            for width in args.widths:
                for repeat in range(1, args.repeats + 1):
                    # With ITER>1 the author's balance kernels atomically
                    # accumulate multiple products in the same output.
                    log = run([driver, input_path, packed, str(width), "1", "16"],
                              args.out / f"{label}-n{width}-r{repeat}.log", timeout=180)
                    for method, elapsed, mismatches in parse_driver(log):
                        records.append(dict(matrix=fixture, width=width, repeat=repeat, method=method,
                                            author_event_ms=elapsed, author_mismatches=mismatches))
                print(f"{label} N={width}: {args.repeats} native checks recorded", flush=True)

    with (args.out / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (args.out / "environment.json").write_text(json.dumps(dict(
        author_commit=AUTHOR_COMMIT, harness_sha256=digest(Path(__file__)), preprocessor_sha256=digest(preprocessor), driver_sha256=digest(driver),
        driver=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                       text=True).splitlines(),
        row_block=ROW_BLOCK, column_width="auto", threshold=0.8, iterations=1, balance_size=16, fixtures=fixtures,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
