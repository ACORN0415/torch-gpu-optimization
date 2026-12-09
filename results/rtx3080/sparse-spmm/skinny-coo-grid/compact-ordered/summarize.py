"""Compare compact plans and ordered CSR edge chunks with the existing baselines."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median


def case(row):
    return row["matrix"], row["dtype"], int(row["width"]), row["clock"]


def summarize(paths):
    timings = []
    for path in paths:
        with path.open(newline="") as stream:
            timings.extend(csv.DictReader(stream))
    choices = {
        "reference": ("natural", "cusparse-alg2", "cusparse-alg3-prepared"),
        "scan": ("scan128", "scan256"),
        "compact": ("compact128", "compact256"),
        "ordered": ("ordered128", "ordered256"),
    }
    for (matrix, dtype, width, clock), entries in groupby(sorted(timings, key=case), key=case):
        samples = {}
        allocations = {}
        for row in entries:
            name = row["method"]
            seed = int(row["seed"])
            samples.setdefault(name, {})[seed] = float(row["median_us"])
            allocations[name] = int(row["workspace_bytes"])
        assert all(values.keys() == samples["natural"].keys() for values in samples.values())
        medians = {name: median(values.values()) for name, values in samples.items()}
        winners = {family: min(options, key=medians.get) for family, options in choices.items()}
        comparison = {}
        for family, name in winners.items():
            comparison[f"{family}_method"] = name
            comparison[f"{family}_us"] = round(medians[name], 5)
            comparison[f"{family}_bytes"] = allocations[name]
        base, ordered = (samples[winners[family]] for family in ("reference", "ordered"))
        changes = [100 * (1 - ordered[seed] / baseline) for seed, baseline in base.items()]
        yield dict(matrix=matrix, dtype=dtype, width=width, clock=clock, **comparison,
                   ordered_saving_pct=round(median(changes), 3), ordered_worst_seed_pct=round(min(changes), 3))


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


if __name__ == "__main__":
    main()
