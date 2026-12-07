"""Generate masks with low- and high-key tiles sharing one residual workload."""

import argparse
import gzip
from pathlib import Path
import random


def write_mask(path, pools):
    rng = random.Random(1211)
    rows = 8192
    with path.open("wb") as output, gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as stream:
        for start in range(0, rows, 16):
            pool = pools[(start // 16) % len(pools)]
            keys = rng.sample(range(rows), pool) if pool < rows else range(rows)
            for row in range(start, start + 16):
                stream.write("".join(f"{row} {key}\n" for key in sorted(rng.sample(keys, 16))).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for low in (32, 64):
        for high_windows in (1, 4, 7):
            pools = (128,) * high_windows + (low,) * (8 - high_windows) + (8192,) * 8
            write_mask(args.output / f"two-pools-{low}-{high_windows}.txt.gz", pools)


if __name__ == "__main__":
    main()
