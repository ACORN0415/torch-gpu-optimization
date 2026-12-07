"""Report per-mask paired latency changes for candidate attention routes."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median


BASELINES = ("csr-online", "hybrid-mixed", "hybrid-split")


def summarize(path):
    with path.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: (row["matrix"], int(row["seed"])))
    for matrix, matrix_rows in groupby(rows, key=lambda row: row["matrix"]):
        trials = {}
        modes = {}
        for seed, seed_rows in groupby(matrix_rows, key=lambda row: int(row["seed"])):
            trials[seed] = {}
            for row in seed_rows:
                modes[row["mode"]] = row
                trials[seed][row["mode"]] = float(row["graph_us"])
        for mode, metadata in modes.items():
            times = [trial[mode] for trial in trials.values()]
            paired = {
                f"saving_vs_{base}_pct": round(median(
                    100 * (1 - trial[mode] / trial[base]) for trial in trials.values()), 3)
                for base in BASELINES if base in modes
            }
            paired = {f"saving_vs_{base}_pct": paired.get(f"saving_vs_{base}_pct", "") for base in BASELINES}
            yield dict(matrix=matrix, mode=mode, graph_us=round(median(times), 5),
                       window_edges=metadata["candidate_window_edges"],
                       tile_groups=metadata["candidate_tile_groups"],
                       plan_bytes=metadata["candidate_plan_bytes"], **paired)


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
