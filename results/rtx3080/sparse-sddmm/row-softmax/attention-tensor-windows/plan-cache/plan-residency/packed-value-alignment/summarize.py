"""Compare paired projection and end-to-end pipeline latencies by layout."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    def condition(row):
        return row["matrix"], int(row["width"])

    def seed(row):
        return int(row["seed"])

    for (matrix, width), entries in groupby(sorted(rows, key=lambda row: (*condition(row), seed(row))), key=condition):
        trials = [{(r["layout"], r["schedule"]): r for r in group}
                  for _, group in groupby(entries, key=seed)]
        names = list(trials[0])
        fastest_by_layout = {}
        for layout, schedule in names:
            times = [float(trial[layout, schedule]["pipeline_us"]) for trial in trials]
            seconds = median(times)
            if layout not in fastest_by_layout or seconds < fastest_by_layout[layout][0]:
                fastest_by_layout[layout] = seconds, schedule
        for layout, schedule in names:
            first = trials[0][layout, schedule]
            names_and_values = {
                metric: median(float(trial[layout, schedule][f"{metric}_us"]) for trial in trials)
                for metric in ("pipeline", "projection")
            }
            gain = {}
            for baseline in ("compact", "all-16", "matched-unaligned", "matched-copy"):
                gain[f"pipeline_gain_vs_{baseline}_pct"] = round(median(
                    100 * (1 - float(trial[layout, schedule]["pipeline_us"])
                           / float(trial[baseline, schedule]["pipeline_us"]))
                    for trial in trials), 3)
            yield dict(matrix=matrix, width=width, layout=layout, schedule=schedule, pitch=first["pitch"],
                       v_pitch=first["v_pitch"], v_offset=first["v_offset"],
                       qkv_bytes=first["qkv_bytes"], copy_bytes=first["copy_bytes"],
                       best_schedule=fastest_by_layout[layout][1],
                       **{f"{metric}_us": round(value, 5) for metric, value in names_and_values.items()},
                       **gain)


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
