"""Summarize matched split-edge masking results."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(paths):
    pairs = defaultdict(dict)
    for path in paths:
        with path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                block = int(row["method"].removeprefix("skip").removeprefix("keep"))
                key = row["matrix"], row["dtype"], int(row["width"]), block, row["clock"]
                pairs[key][int(row["seed"]), row["method"]] = row
    for (matrix, dtype, width, block, clock), group in sorted(pairs.items()):
        seeds = sorted({seed for seed, _ in group})
        before = [group[seed, f"keep{block}"] for seed in seeds]
        after = [group[seed, f"skip{block}"] for seed in seeds]
        baseline = [float(row["median_us"]) for row in before]
        candidate = [float(row["median_us"]) for row in after]
        savings = [100 * (1 - new / old) for old, new in zip(baseline, candidate, strict=True)]
        yield dict(matrix=matrix, dtype=dtype, width=width, block=block, clock=clock,
                   seed_count=len(seeds), limits=int(after[0]["limits"]),
                   keep_chunk_bytes=int(before[0]["chunk_bytes"]), skip_chunk_bytes=int(after[0]["chunk_bytes"]),
                   keep_plan_bytes=int(before[0]["workspace_bytes"]), skip_plan_bytes=int(after[0]["workspace_bytes"]),
                   keep_us=round(median(baseline), 5), skip_us=round(median(candidate), 5),
                   time_saving_pct=round(median(savings), 3), worst_seed_saving_pct=round(min(savings), 3))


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
