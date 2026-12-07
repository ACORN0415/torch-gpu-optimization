"""Compare calibrated route decisions on independent long replay measurements."""

import argparse
import csv
from itertools import groupby
from math import ceil
from pathlib import Path


BASELINE = "csr-online-w4"
HORIZONS = (64, 256, 1024)


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))

    def case(row):
        return row["matrix"], int(row["value_width"]), int(row["seed"])

    for (matrix, width, seed), values in groupby(sorted(rows, key=case), key=case):
        trial = list(values)
        first = trial[0]
        times = {row["mode"]: float(row["graph_us"]) for row in trial}
        original = times[BASELINE]
        fastest = min(times, key=times.__getitem__)
        best = times[fastest]
        queue_experiment = "queue_chosen" in first
        base_probe = "short-eager" if queue_experiment else "separate"
        choices = ((base_probe, first["chosen"], float(first["probe_wall_us"])),
                   ("combined", first["combined_chosen"], float(first["combined_probe_wall_us"])))
        horizons = HORIZONS
        if "eager_chosen" in first:
            choices += (("eager", first["eager_chosen"], float(first["eager_probe_wall_us"])),)
            horizons = (16, *HORIZONS)
        if queue_experiment:
            queue_overhead = float(first["queue_probe_wall_us"])
            queue_choice = first["queue_chosen"]
            guarded_choice = queue_choice if first["queue_filled"] == "True" else BASELINE
            choices += (("queued", queue_choice, queue_overhead),
                        ("queued-guarded", guarded_choice, queue_overhead))
            horizons = (16, *HORIZONS)
        for probe, picked, overhead in choices:
            actual = times[picked]
            saving = original - actual
            yield dict(matrix=matrix, width=width, seed=seed, probe=probe, picked=picked, fastest=fastest,
                       picked_us=actual, fastest_us=best, csr_us=original, probe_wall_us=overhead,
                       regret_pct=round(100 * (actual / best - 1), 3),
                       per_call_saving_pct=round(100 * saving / original, 3),
                       breakeven_calls=ceil(overhead / saving) if saving > 0 else "",
                       **({"queue_filled": first["queue_filled"] if probe.startswith("queued") else ""}
                          if queue_experiment else {}),
                       **{f"net_saving_{calls}_pct": round(100 * (saving - overhead / calls) / original, 3)
                          for calls in horizons})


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


if __name__ == "__main__":
    main()
