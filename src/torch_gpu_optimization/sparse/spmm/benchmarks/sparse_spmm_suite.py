"""Run matched SpMM trials sequentially and summarize their per-shape winners."""

import argparse
import csv
from collections import defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import monotonic

import torch

from torch_gpu_optimization._paths import REPO_ROOT

from torch_gpu_optimization.sparse.spmm.sparse_spmm_cusparse import CUSPARSE_METHODS, cusparse_version
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_k_bucket_bench import AVAILABLE_METHODS, EXTRA_FIXTURES, FIXTURES


DEFAULT_METHODS = (
    "fixed-gather-w4-n64", "bucket-gather-w4-n64",
    "bucket-gather-heavy-first-w4-n64", "bucket-gather-interleave-w4-n64",
    "fixed-prepared-w2-n64", "bucket-prepared-w2-n64",
    "bucket-prepared-heavy-first-w2-n64", "bucket-prepared-interleave-w2-n64", "csr",
)
SYNTHETIC = ("shared32", "mixed-k")


def suite_jobs(manifest):
    shapes = tuple(tuple(shape) for shape in manifest["synthetic_shapes"])
    targets = [(case, matrix, shape) for case, matrix in enumerate((*FIXTURES, *EXTRA_FIXTURES))
               if matrix in manifest["fixtures"]
               for shape in (shapes if matrix in SYNTHETIC else (None,))]
    return list(itertools.product(targets, manifest["widths"], manifest["dtypes"], manifest["seeds"]))


def trial_label(matrix, shape, width, dtype, seed):
    fixture = matrix.removesuffix(".tar.gz").removesuffix(".txt.gz")
    dimensions = f"-m{shape[0]}-k{shape[1]}" if shape is not None else ""
    return f"{fixture}{dimensions}-n{width}-{dtype}-s{seed}"


def shape_arg(text):
    try:
        rows, cols = map(int, text.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("use ROWSxCOLS, for example 1537x2048") from error
    if rows < 1 or cols < 769:
        raise argparse.ArgumentTypeError("synthetic shapes need at least one row and 769 columns")
    return rows, cols


def atomic_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    temporary.replace(path)


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def load_trial(path, methods, matrix, width, dtype, seed, shape):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(methods) or {row["method"] for row in rows} != set(methods):
        raise ValueError(f"Incomplete methods in {path}")
    observed_shapes = set()
    for row in rows:
        if (row["matrix"], int(row["width"]), row["dtype"], int(row["seed"])) != (matrix, width, dtype, seed):
            raise ValueError(f"Mismatched fixture, width, dtype or seed in {path}")
        observed_shape = (int(row["rows"]), int(row["cols"]))
        observed_shapes.add(observed_shape)
        if min(observed_shape) < 1 or (shape is not None and observed_shape != shape):
            raise ValueError(f"Mismatched synthetic shape in {path}")
        samples = list(map(float, row["rounds_us"].split()))
        if len(samples) != 9 or any(not math.isfinite(v) or v <= 0 for v in samples):
            raise ValueError(f"Invalid timing samples in {path}")
        if not math.isclose(float(row["graph_us"]), median(samples), rel_tol=0, abs_tol=5.1e-6):
            raise ValueError(f"Timing median disagrees with raw samples in {path}")
        metadata = [float(row[key]) for key in
                    ("max_abs_error", "work_order_prep_ms", "k_bucket_prep_ms")]
        if "library_prep_ms" in row:
            metadata.append(float(row["library_prep_ms"]))
        if any(not math.isfinite(v) or v < 0 for v in metadata):
            raise ValueError(f"Invalid error or preparation measurements in {path}")
        if not 0 <= int(row["work_order_bytes"]) <= int(row["bytes"]):
            raise ValueError(f"Invalid plan sizes in {path}")
    if len(observed_shapes) != 1:
        raise ValueError(f"Methods use different shapes in {path}")
    return rows


def write_summary(destination, trials):
    groups = defaultdict(list)
    for rows in trials:
        for row in rows:
            keys = ("matrix", "rows", "cols", "width", "dtype", "method")
            groups[tuple(row[key] for key in keys)].append(row)
    summary = []
    winners = {}
    for (matrix, m, k, n, dtype, method), rows in sorted(groups.items()):
        timed = [float(v) for row in rows for v in row["rounds_us"].split()]
        seeds = [float(row["graph_us"]) for row in rows]
        record = dict(matrix=matrix, rows=m, cols=k, width=n, dtype=dtype, method=method,
                      seeds=len(rows), batches=len(timed), graph_us=median(timed),
                      min_seed_us=min(seeds), max_seed_us=max(seeds),
                      median_plan_bytes=median(int(row["bytes"]) for row in rows),
                      median_work_order_bytes=median(int(row["work_order_bytes"]) for row in rows),
                      median_work_order_prep_ms=median(float(row["work_order_prep_ms"]) for row in rows),
                      max_abs_error=max(float(row["max_abs_error"]) for row in rows))
        if "library_prep_ms" in rows[0]:
            record["median_library_prep_ms"] = median(float(row["library_prep_ms"]) for row in rows)
        summary.append(record)
        family = "prepared" if "-prepared-" in method else "gather" if "-gather-" in method else method
        for cohort in ("overall", family):
            group = (matrix, m, k, n, dtype, cohort)
            if group not in winners or record["graph_us"] < winners[group]["graph_us"]:
                winners[group] = record

    for filename, records in (
        ("summary.csv", summary),
        ("winners.csv", [dict(cohort=key[-1], **record) for key, record in sorted(winners.items())]),
    ):
        with (destination / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixtures", nargs="+", choices=(*FIXTURES, *EXTRA_FIXTURES), default=FIXTURES)
    parser.add_argument("--widths", type=int, nargs="+", default=(64, 67, 128))
    parser.add_argument("--dtypes", nargs="+", choices=("fp16", "bf16"), default=("fp16",))
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--synthetic-shapes", type=shape_arg, nargs="+", default=((1537, 2048), (8192, 8192)))
    parser.add_argument("--methods", nargs="+", choices=AVAILABLE_METHODS, default=DEFAULT_METHODS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.widths) < 1:
        parser.error("all output widths must be positive")

    output = args.out.resolve()
    matrix_dir = args.matrix_dir.resolve()
    fixtures = tuple(dict.fromkeys(args.fixtures))
    widths = tuple(dict.fromkeys(args.widths))
    dtypes = tuple(dict.fromkeys(args.dtypes))
    seeds = tuple(dict.fromkeys(args.seeds))
    shapes = tuple(dict.fromkeys(args.synthetic_shapes))
    methods = tuple(dict.fromkeys(args.methods))
    workspace = REPO_ROOT
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    spmm = "src/torch_gpu_optimization/sparse/spmm/"
    files = tuple(spmm + name for name in (
        "benchmarks/sparse_spmm_suite.py", "benchmarks/sparse_spmm_k_bucket_bench.py",
        "sparse_spmm_hybrid.py", "sparse_spmm_balance.py", "sparse_spmm.py",
        "sparse_spmm_packed.py", "benchmarks/sparse_spmm_locality_bench.py",
    )) + (
        "src/torch_gpu_optimization/linear/benchmarks/linear_gemv_reducer_bench.py",
        "src/torch_gpu_optimization/sparse/weights/benchmarks/sparse_weight_residual_tune.py",
    )
    use_cusparse = any(method in CUSPARSE_METHODS for method in methods)
    if use_cusparse:
        files += (spmm + "sparse_spmm_cusparse.py",)
    source_hashes = {name: digest(workspace / name) for name in files}
    manifest = dict(source_commit=revision,
                    source_sha256=source_hashes,
                    gpu=subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version",
                                                 "--format=csv,noheader"], text=True).splitlines(),
                    matrix_inputs={name: digest(matrix_dir / name)
                                   for name in fixtures if name not in SYNTHETIC},
                    fixtures=list(fixtures), widths=list(widths), dtypes=list(dtypes), seeds=list(seeds),
                    synthetic_shapes=[list(shape) for shape in shapes], methods=list(methods))
    if use_cusparse:
        manifest["cusparse_version"] = cusparse_version()
        manifest["torch_version"] = str(torch.__version__)
    manifest_path = output / "manifest.json"
    raw = output / "raw"
    logs = output / "logs"
    if manifest_path.exists():
        if not args.resume or json.loads(manifest_path.read_text()) != manifest:
            parser.error("the output already has a suite; resume the matching suite or choose a new output directory")
    else:
        if args.resume or any(raw.glob("*.csv")):
            parser.error("a matching manifest is required to reuse existing results")
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(manifest_path, manifest)
    jobs = suite_jobs(manifest)
    raw.mkdir(exist_ok=True)
    logs.mkdir(exist_ok=True)

    env = dict(os.environ)
    env.setdefault("OMP_NUM_THREADS", "2")
    trials = []
    start = monotonic()
    for i, ((case, matrix, shape), width, dtype, seed) in enumerate(jobs, 1):
        if any(digest(workspace / name) != expected for name, expected in source_hashes.items()):
            raise SystemExit("SpMM benchmark source changed while this suite was running")
        label = trial_label(matrix, shape, width, dtype, seed)
        path = raw / f"{label}.csv"
        log = logs / f"{label}.log"
        atomic_json(output / "progress.json", dict(completed=i - 1, total=len(jobs), running=label,
                                                    elapsed_seconds=round(monotonic() - start, 1)))
        if args.resume and path.exists():
            row_data = load_trial(path, methods, matrix, width, dtype, seed, shape)
        else:
            pending = path.with_suffix(".partial.csv")
            command = [sys.executable, "-m", "torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_k_bucket_bench",
                       "--matrix-dir", str(matrix_dir), "--case", str(case), "--width", str(width),
                       "--dtype", dtype, "--seed", str(seed), "--out", str(pending), "--methods", *methods]
            if shape is not None:
                command.extend(("--synthetic-shape", *map(str, shape)))
            with log.open("w") as stream:
                result = subprocess.run(command, cwd=workspace, env=env, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f"{label} failed with exit code {result.returncode}; see {log}")
            row_data = load_trial(pending, methods, matrix, width, dtype, seed, shape)
            pending.replace(path)
        trials.append(row_data)
        print(f"[{i}/{len(jobs)}] {label} complete", flush=True)

    write_summary(output, trials)
    atomic_json(output / "progress.json", dict(completed=len(jobs), total=len(jobs), running=None,
                                                elapsed_seconds=round(monotonic() - start, 1)))
    print(f"Summary and winners saved in {output}", flush=True)


if __name__ == "__main__":
    main()
