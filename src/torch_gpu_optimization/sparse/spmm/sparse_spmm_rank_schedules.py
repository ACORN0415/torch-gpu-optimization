"""Rank SpMM block orderings by paired per-seed measurements."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_suite import load_trial, suite_jobs, trial_label

SHAPE_FIELDS = ("matrix", "rows", "cols", "width", "dtype")


def comparison_rows(suite):
    manifest = json.loads((suite / "manifest.json").read_text())
    seeds = sorted(manifest["seeds"])
    groups = defaultdict(lambda: defaultdict(dict))
    fixture_shapes = {}
    for (_, matrix, dimensions), width, dtype, seed in suite_jobs(manifest):
        path = suite / "raw" / f"{trial_label(matrix, dimensions, width, dtype, seed)}.csv"
        if not path.exists():
            continue
        rows = load_trial(path, manifest["methods"], matrix, width, dtype, seed, dimensions)
        observed = (rows[0]["rows"], rows[0]["cols"])
        if fixture_shapes.setdefault((matrix, dimensions), observed) != observed:
            raise ValueError(f"Fixture dimensions changed across trials in {path}")
        for row in rows:
            shape = tuple(row[key] for key in SHAPE_FIELDS)
            groups[shape][row["method"]][seed] = row

    for shape, methods in sorted(groups.items()):
        for method, runs in sorted(methods.items()):
            strategy = next((label for label in ("heavy-first", "interleave") if f"-{label}-" in method), None)
            if strategy is None:
                continue
            control = method.replace(f"-{strategy}-", "-", 1)
            baseline_runs = methods.get(control)
            if baseline_runs is None:
                continue
            if sorted(runs) != seeds or sorted(baseline_runs) != seeds:
                continue
            paired_ratios = [float(runs[s]["graph_us"]) / float(baseline_runs[s]["graph_us"]) for s in seeds]
            yield dict(zip(SHAPE_FIELDS, shape)) | dict(
                control=control, method=method, strategy=strategy, seeds=len(seeds),
                wins=sum(ratio < 1 for ratio in paired_ratios),
                paired_gain_pct=100 * (1 - median(paired_ratios)),
                worst_seed_gain_pct=100 * (1 - max(paired_ratios)),
                control_pooled_us=median(float(v) for r in baseline_runs.values() for v in r["rounds_us"].split()),
                candidate_pooled_us=median(float(v) for r in runs.values() for v in r["rounds_us"].split()),
                order_bytes=max(int(row["work_order_bytes"]) for row in runs.values()),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = list(comparison_rows(args.suite))
    if not rows:
        parser.error("no complete matched scheduling controls in the suite")
    rankings = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in (*SHAPE_FIELDS, "control"))
        rankings[key].append(row)

    for candidates in rankings.values():
        best = max(candidates, key=lambda row: row["paired_gain_pct"])
        chosen = best["method"] if best["paired_gain_pct"] > 0 else best["control"]
        for row in candidates:
            row["selected_method"] = chosen

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} paired schedule comparisons saved in {args.out}")


if __name__ == "__main__":
    main()
