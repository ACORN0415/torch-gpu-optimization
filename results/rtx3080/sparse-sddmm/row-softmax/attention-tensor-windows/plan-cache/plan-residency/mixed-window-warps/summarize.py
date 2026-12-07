"""Aggregate paired warp-count and key-tile-limit comparisons."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median


def saving(candidate, baseline):
    return 100 * (1 - candidate / baseline)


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
        modes = [name.removesuffix("-w2") for name in trials[0] if name.endswith("-w2")]
        for mode in modes:
            time2 = [trial[f"{mode}-w2"] for trial in trials]
            time4 = [trial[f"{mode}-w4"] for trial in trials]
            gains = [saving(two, four) for two, four in zip(time2, time4, strict=True)]
            matched = {}
            for warps in (2, 4):
                baseline = f"hybrid-mixed-w{warps}"
                values = [saving(trial[f"{mode}-w{warps}"], trial[baseline])
                          for trial in trials if baseline in trial]
                matched[f"gain_vs_full_mix_w{warps}_pct"] = round(median(values), 3) if values else ""
            yield dict(matrix=matrix, value_width=width, mode=mode,
                       w2_us=round(median(time2), 5), w4_us=round(median(time4), 5),
                       w2_gain_pct=round(median(gains), 3), w2_wins=sum(value > 0 for value in gains),
                       **matched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = list(summarize(args.timings))
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)


if __name__ == "__main__":
    main()
