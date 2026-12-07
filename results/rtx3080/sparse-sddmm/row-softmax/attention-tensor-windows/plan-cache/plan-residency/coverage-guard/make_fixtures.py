"""Write controlled CSR-mask fixtures with fixed degree and varied key locality."""

import argparse
import gzip
from pathlib import Path
import random
import tarfile


def locality_mask(path, *, local_windows, key_pool):
    rows = 8192
    rng = random.Random(1147 + key_pool)
    with path.open("wb") as output, gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as stream:
        for start in range(0, rows, 16):
            if (start // 16) % 16 < local_windows:
                keys = rng.sample(range(rows), key_pool)
            else:
                keys = range(rows)
            for row in range(start, start + 16):
                stream.write("".join(f"{row} {key}\n" for key in sorted(rng.sample(keys, 16))).encode())


def matrix_archive(source, dest):
    name = source.stem + ".tar.gz"
    with (dest / name).open("wb") as output, gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as stream:
        with tarfile.open(fileobj=stream, mode="w") as archive, source.open("rb") as data:
            info = tarfile.TarInfo(source.name)
            info.size = source.stat().st_size
            archive.addfile(info, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--matrix-market", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for source in args.matrix_market:
        matrix_archive(source, args.output)
    for pool in (32, 128):
        for windows in (2, 4, 8, 14):
            locality_mask(args.output / f"locality-{pool}-{windows}.txt.gz",
                          local_windows=windows, key_pool=pool)


if __name__ == "__main__":
    main()
