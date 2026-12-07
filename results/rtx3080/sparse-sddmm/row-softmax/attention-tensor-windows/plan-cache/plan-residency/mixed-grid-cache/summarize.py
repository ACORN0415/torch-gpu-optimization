"""Aggregate paired cache speedups for host timing and matched GPU replay."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median


METRICS = ("submit_us", "wall_us", "capture_us", "graph_us")


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    def condition(row):
        return row["matrix"], row["schedule"], int(row["seed"])

    for (matrix, schedule, seed), entries in groupby(sorted(rows, key=condition), key=condition):
        pair = {r["mode"]: r for r in entries}
        original, cached = pair["inline"], pair["cache"]
        assert original["residual_bands"] == cached["residual_bands"]
        paired = {}
        for metric in METRICS:
            after, before = float(cached[metric]), float(original[metric])
            paired[f"inline_{metric}"] = before
            paired[f"cache_{metric}"] = after
            paired[f"saving_{metric.removesuffix('_us')}_pct"] = round(100 * (1 - after / before), 3)
        yield dict(matrix=matrix, schedule=schedule, seed=seed, residual_bands=original["residual_bands"], **paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(summarize(args.timings))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for metric in METRICS:
        values = [row[f"saving_{metric.removesuffix('_us')}_pct"] for row in rows]
        print(metric, "median", round(median(values), 3), "min", min(values), "max", max(values),
              "wins", sum(x > 0 for x in values), "/", len(values))


if __name__ == "__main__":
    main()
