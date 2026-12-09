"""Summarize independent timing, probe cost and reuse break-even by graph."""

import argparse
import csv
from itertools import groupby
from math import ceil
from pathlib import Path
from statistics import median


BASELINE = "csr-online"
HORIZONS = (64, 256, 1024)


def summarize(rows):
    baseline = float(next(row["graph_us"] for row in rows if row["mode"] == BASELINE))
    fastest = min(rows, key=lambda row: float(row["graph_us"]))
    selected = next(row for row in rows if row["mode"] == row["chosen"])
    chosen_us = float(selected["graph_us"])
    probe_us = float(selected["probe_wall_us"])
    saving = baseline - chosen_us
    return dict(
        chosen=selected["mode"], fastest=fastest["mode"],
        probe_wall_us=probe_us,
        regret_pct=round(100 * (chosen_us / float(fastest["graph_us"]) - 1), 3),
        steady_saving_pct=round(100 * saving / baseline, 3),
        breakeven_calls=ceil(probe_us / saving) if saving > 0 else "",
        **{f"net_saving_{calls}_pct": round(100 * (saving - probe_us / calls) / baseline, 3)
           for calls in HORIZONS},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    def key(row):
        return row["matrix"], int(row["seed"])

    with args.timings.open(newline="") as stream:
        result = [dict(matrix=matrix, seed=seed, **summarize(list(rows)))
                  for (matrix, seed), rows in groupby(sorted(csv.DictReader(stream), key=key), key=key)]
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    for graph, rows in groupby(result, key=lambda row: row["matrix"]):
        trials = list(rows)
        values = [row["breakeven_calls"] for row in trials if row["breakeven_calls"] != ""]
        print(graph, ", ".join(row["chosen"] for row in trials),
              median(row["probe_wall_us"] for row in trials),
              max(row["regret_pct"] for row in trials),
              median(row["steady_saving_pct"] for row in trials),
              median(values) if values else "—",
              *(median(row[f"net_saving_{calls}_pct"] for row in trials) for calls in HORIZONS))


if __name__ == "__main__":
    main()
