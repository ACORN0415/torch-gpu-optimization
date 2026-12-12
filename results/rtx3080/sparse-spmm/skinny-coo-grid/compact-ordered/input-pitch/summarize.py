"""Calculate per-seed savings against identical contiguous input."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


def summarize(paths):
    groups = defaultdict(dict)
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                key = row["matrix"], row["dtype"], int(row["width"]), int(row["block"]), row["clock"]
                groups[key][int(row["seed"]), row["mode"]] = row
    for (matrix, dtype, width, block, clock), group in sorted(groups.items()):
        seeds = sorted({seed for seed, _ in group})
        baseline = [group[seed, "contiguous"] for seed in seeds]
        for mode in ("pitch4", "pitch8", "copy4"):
            candidate = [group[seed, mode] for seed in seeds]
            prior = [float(row["median_us"]) for row in baseline]
            updated = [float(row["median_us"]) for row in candidate]
            savings = [100 * (1 - new / old) for old, new in zip(prior, updated, strict=True)]
            yield dict(matrix=matrix, dtype=dtype, width=width, block=block, clock=clock, mode=mode,
                       contiguous_bytes=baseline[0]["backing_bytes"], candidate_bytes=candidate[0]["backing_bytes"],
                       contiguous_us=round(median(prior), 5), candidate_us=round(median(updated), 5),
                       max_cross_error=max(float(row["max_cross_error"]) for row in candidate),
                       median_saving_pct=round(median(savings), 3), worst_seed_saving_pct=round(min(savings), 3))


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
