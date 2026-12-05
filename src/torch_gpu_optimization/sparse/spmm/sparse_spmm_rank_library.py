"""Compare matched SpMM implementations with selection tested on held-out seeds."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

from torch_gpu_optimization.sparse.spmm.sparse_spmm_cusparse import CUSPARSE_METHODS
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_suite import load_trial, suite_jobs, trial_label


def fastest(candidates, seeds):
    return min(candidates, key=lambda method: (median(candidates[method][s] for s in seeds), method))


def compare(suite):
    manifest = json.loads((suite / "manifest.json").read_text())
    methods = manifest["methods"]
    seeds = tuple(manifest["seeds"])
    if len(seeds) < 3 or not any(method in CUSPARSE_METHODS for method in methods):
        raise ValueError("comparison requires at least three seeds and a cuSPARSE method")
    if all(method in CUSPARSE_METHODS for method in methods):
        raise ValueError("comparison requires a custom SpMM method")

    cases = defaultdict(lambda: defaultdict(dict))
    for (_, fixture, shape), width, dtype, seed in suite_jobs(manifest):
        path = suite / "raw" / f"{trial_label(fixture, shape, width, dtype, seed)}.csv"
        for row in load_trial(path, methods, fixture, width, dtype, seed, shape):
            key = (fixture, int(row["rows"]), int(row["cols"]), width, dtype)
            cases[key][row["method"]][seed] = float(row["graph_us"])

    for (fixture, rows, cols, width, dtype), observed in sorted(cases.items()):
        if any(set(timings) != set(seeds) for timings in observed.values()):
            raise ValueError(f"missing seeds for {fixture} {rows}x{cols} N={width} {dtype}")
        custom = {method: times for method, times in observed.items() if method not in CUSPARSE_METHODS}
        library = {method: times for method, times in observed.items() if method in CUSPARSE_METHODS}
        folds = []
        gains = []
        for held_out in seeds:
            training = tuple(seed for seed in seeds if seed != held_out)
            custom_method = fastest(custom, training)
            library_method = fastest(library, training)
            custom_us = custom[custom_method][held_out]
            library_us = library[library_method][held_out]
            gains.append(100 * (1 - custom_us / library_us))
            folds.append(dict(seed=held_out, custom=custom_method, custom_us=custom_us,
                              cusparse=library_method, cusparse_us=library_us))

        custom_method = fastest(custom, seeds)
        library_method = fastest(library, seeds)
        yield dict(matrix=fixture, rows=rows, cols=cols, width=width, dtype=dtype,
                   custom_method=custom_method, custom_us=median(custom[custom_method].values()),
                   cusparse_method=library_method, cusparse_us=median(library[library_method].values()),
                   held_out_custom_wins=sum(gain > 0 for gain in gains),
                   held_out_min_gain_pct=min(gains), held_out_median_gain_pct=median(gains),
                   held_out_max_gain_pct=max(gains), held_out_trials=json.dumps(folds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    results = list(compare(args.suite))
    if not results:
        parser.error("the suite contains no comparable cases")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
