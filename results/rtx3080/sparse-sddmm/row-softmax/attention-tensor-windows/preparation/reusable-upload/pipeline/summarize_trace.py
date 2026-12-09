"""Summarize H2D overlap with kernels from the benchmark's Nsight SQLite captures."""

import argparse
import csv
from pathlib import Path
import sqlite3
import sys


def read_capture(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        count, bytes_copied, copy_ns = db.execute("""
            SELECT count(*), sum(bytes), sum(end - start)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind = 1
        """).fetchone()
        kernels, kernel_streams = db.execute("""
            SELECT count(*), count(DISTINCT streamId) FROM CUPTI_ACTIVITY_KIND_KERNEL
        """).fetchone()
        if count != 64 or not copy_ns or kernels < 64 or kernel_streams != 1:
            raise ValueError(f"{path}: expected 64 uploads and attention work on one compute stream")
        overlap_ns, cross_stream = db.execute("""
            SELECT coalesce(sum(min(copy.end, kernel.end) - max(copy.start, kernel.start)), 0),
                   count(DISTINCT CASE WHEN copy.streamId <> kernel.streamId THEN copy.streamId END)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY AS copy
            JOIN CUPTI_ACTIVITY_KIND_KERNEL AS kernel
                ON copy.deviceId = kernel.deviceId AND copy.contextId = kernel.contextId
                AND copy.start < kernel.end AND kernel.start < copy.end
            WHERE copy.copyKind = 1
        """).fetchone()
        if overlap_ns > copy_ns:
            raise ValueError(f"{path}: overlapping kernels caused duplicate copy time")
        return (path.stem, count, kernels, bytes_copied, round(copy_ns / 1000, 3),
                round(overlap_ns / 1000, 3), round(100 * overlap_ns / copy_ns, 3), cross_stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", nargs="+", type=Path)
    args = parser.parse_args()
    rows = [read_capture(path) for path in args.captures]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("capture", "h2d_copies", "kernels", "h2d_bytes", "h2d_us", "overlap_us", "overlap_pct",
                     "overlapping_copy_streams"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
