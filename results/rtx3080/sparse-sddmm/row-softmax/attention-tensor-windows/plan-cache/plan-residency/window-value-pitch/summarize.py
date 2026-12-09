"""Compare matched row pitches and estimate the reuse cost of preparing aligned values."""

import argparse
import csv
from itertools import groupby
from math import ceil
from pathlib import Path
from statistics import median


def aggregate(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    def condition(row):
        return row["matrix"], int(row["value_width"])

    def seed(row):
        return int(row["seed"])

    for (matrix, width), subset in groupby(sorted(rows, key=lambda row: (*condition(row), seed(row))), key=condition):
        trials = [{(r["route"], r["warps"], r["layout"]): r for r in group}
                  for _, group in groupby(subset, key=seed)]
        methods = list(dict.fromkeys((route, warps) for route, warps, _ in trials[0]))
        for route, warps in methods:
            compact = [float(trial[route, warps, "compact"]["graph_us"]) for trial in trials]
            aligned = [float(trial[route, warps, "aligned"]["graph_us"]) for trial in trials]
            gain = [100 * (1 - a / c) for a, c in zip(aligned, compact, strict=True)]
            copies = [float(trial[route, warps, "aligned"]["copy_us"]) for trial in trials]
            payback = [ceil(copy / (c - a)) for a, c, copy in zip(aligned, compact, copies, strict=True) if a < c]
            yield dict(matrix=matrix, width=width, route=route, warps=warps,
                       compact_us=round(median(compact), 5), aligned_us=round(median(aligned), 5),
                       aligned_gain_pct=round(median(gain), 3), wins=len(payback),
                       copy_us=round(median(copies), 5),
                       payback_calls=median(payback) if len(payback) == len(trials) else "",
                       extra_value_bytes=trials[0][route, warps, "aligned"]["extra_value_bytes"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = list(aggregate(args.timings))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
