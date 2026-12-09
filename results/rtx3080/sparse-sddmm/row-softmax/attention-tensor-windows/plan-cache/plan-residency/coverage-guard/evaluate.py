"""Fit a single coverage cutoff on the earlier probe data, then score disjoint masks."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median


CSR = "csr-online"
MIXED = "hybrid-mixed"


def load(path):
    with path.open(newline="") as stream:
        data = sorted(csv.DictReader(stream), key=lambda row: (row["matrix"], int(row["seed"])))
    for matrix, rows in groupby(data, key=lambda row: row["matrix"]):
        trials = {}
        for seed, values in groupby(rows, key=lambda row: int(row["seed"])):
            timing = {}
            for row in values:
                coverage = int(row["window_edges"]) / int(row["edges"])
                timing[row["mode"]] = float(row["graph_us"])
            trials[seed] = timing
        yield matrix, coverage, trials


def fit(calibration):
    wins, losses = [], []
    for _, coverage, trials in calibration:
        savings = [1 - timings.get(MIXED, timings[CSR]) / timings[CSR] for timings in trials.values()]
        (wins if median(savings) > 0 else losses).append(coverage)
    if not wins or not losses or max(losses) >= min(wins):
        raise ValueError("Calibration does not separate by hybrid edge coverage")
    return (max(losses) + min(wins)) / 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    calibration = list(load(args.calibration))
    evaluation = list(load(args.evaluation))
    if {matrix for matrix, _, _ in calibration} & {matrix for matrix, _, _ in evaluation}:
        parser.error("Use disjoint matrices for calibration and evaluation")
    cutoff = fit(calibration)
    print(f"Frozen cutoff: {cutoff:.6%}")
    result = []
    for matrix, coverage, trials in evaluation:
        for seed, timings in trials.items():
            picked = MIXED if coverage >= cutoff and MIXED in timings else CSR
            fastest = min(timings, key=timings.__getitem__)
            result.append(dict(matrix=matrix, seed=seed, coverage=round(coverage, 7), picked=picked,
                               fastest=fastest, picked_us=timings[picked], fastest_us=timings[fastest],
                               csr_us=timings[CSR],
                               saving_pct=round(100 * (1 - timings[picked] / timings[CSR]), 3),
                               regret_pct=round(100 * (timings[picked] / timings[fastest] - 1), 3),
                               csr_regret_pct=round(100 * (timings[CSR] / timings[fastest] - 1), 3)))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    for matrix, rows in groupby(result, key=lambda row: row["matrix"]):
        trials = list(rows)
        print(matrix, trials[0]["coverage"], trials[0]["picked"],
              median(row["saving_pct"] for row in trials), median(row["regret_pct"] for row in trials),
              max(row["regret_pct"] for row in trials), median(row["csr_regret_pct"] for row in trials))


if __name__ == "__main__":
    main()
