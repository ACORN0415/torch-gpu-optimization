"""Group SpMM timings by fixture, dtype, feature width and clock."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
from statistics import median


def case(row):
    return row["matrix"], row["dtype"], int(row["width"]), row["clock"]


def summarize(paths):
    rows = []
    for path in paths:
        with path.open(newline="") as stream:
            rows.extend(csv.DictReader(stream))
    for (matrix, dtype, width, clock), group in groupby(sorted(rows, key=case), key=case):
        group = list(group)
        samples = {}
        for row in group:
            method = row["method"]
            seed = int(row["seed"])
            measured = samples.setdefault(method, {})
            assert seed not in measured
            measured[seed] = float(row["median_us"])
        assert all(values.keys() == samples["natural"].keys() for values in samples.values())
        medians = {method: median(values.values()) for method, values in samples.items()}
        best_reference = min(("natural", "cusparse-alg2", "cusparse-alg3-prepared"), key=medians.get)
        best_coo = min(("coo128", "coo256", "scan128", "scan256"), key=medians.get)
        baseline = samples[best_reference]
        candidate = samples[best_coo]
        paired = [100 * (1 - candidate[seed] / before) for seed, before in baseline.items()]
        yield dict(matrix=matrix, dtype=dtype, width=width, clock=clock,
                   static_coordinate_bytes=4 * int(group[0]["nnz"]),
                   **{f"{name}_us": round(value, 5) for name, value in sorted(medians.items())},
                   best_reference=best_reference, best_coo=best_coo,
                   median_seed_reduction_pct=round(median(paired), 3),
                   worst_seed_reduction_pct=round(min(paired), 3))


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
