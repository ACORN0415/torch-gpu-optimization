"""Pair graph replay timing with CPU submission and end-to-end timings."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median


METRICS = ("submit_us", "wall_us", "capture_us", "graph_us")


def condition(row):
    return int(row["q_width"]), row["matrix"], row["schedule"], int(row["seed"])


def summarize(paths):
    rows = []
    for path in paths:
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    for (width, matrix, schedule, seed), entries in groupby(sorted(rows, key=condition), key=condition):
        pair = {row["mode"]: row for row in entries}
        assert set(pair) == {"full", "narrow"}
        full, narrow = pair["full"], pair["narrow"]
        metrics = {}
        for metric in METRICS:
            before, after = float(full[metric]), float(narrow[metric])
            metrics[f"full_{metric}"] = before
            metrics[f"narrow_{metric}"] = after
            metrics[f"saving_{metric.removesuffix('_us')}_pct"] = round(100 * (1 - after / before), 3)
        yield dict(q_width=width, matrix=matrix, schedule=schedule, seed=seed, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("timings", type=Path, nargs="+")
    args = parser.parse_args()
    rows = list(summarize(args.timings))
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for width, group in groupby(rows, key=lambda row: row["q_width"]):
        pairs = list(group)
        print("QK", width, "pairs", len(pairs))
        for metric in METRICS:
            values = [row[f"saving_{metric.removesuffix('_us')}_pct"] for row in pairs]
            print(metric, "median", round(median(values), 3), "range", min(values), max(values))


if __name__ == "__main__":
    main()
