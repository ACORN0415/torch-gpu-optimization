"""Aggregate paired, resident plan timings for full and split value products."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    def condition(row):
        return row["matrix"], int(row["value_width"])

    def seed(row):
        return int(row["seed"])

    for (matrix, width), subset in groupby(sorted(rows, key=lambda row: (*condition(row), seed(row))), key=condition):
        trials = []
        for _, replicates in groupby(subset, key=seed):
            trials.append({row["mode"]: float(row["graph_us"]) for row in replicates})
        medians = {mode: median(trial[mode] for trial in trials) for mode in trials[0]}
        fastest = min(medians, key=medians.__getitem__)
        fastest_full = min((mode for mode in medians if "-split-v-" not in mode), key=medians.__getitem__)
        for variant in medians:
            if "-split-v-" not in variant:
                continue
            baseline = variant.replace("-split-v-", "-")
            full = [trial[baseline] for trial in trials]
            tiled = [trial[variant] for trial in trials]
            savings = [100 * (1 - a / b) for a, b in zip(tiled, full, strict=True)]
            yield dict(matrix=matrix, value_width=width, mode=baseline,
                       full_us=round(median(full), 5), split_v_us=round(median(tiled), 5),
                       split_v_gain_pct=round(median(savings), 3),
                       split_v_wins=sum(value > 0 for value in savings),
                       fastest_full=fastest_full, best_full_us=round(medians[fastest_full], 5),
                       fastest=fastest, best_us=round(medians[fastest], 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = list(summarize(args.timings))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
