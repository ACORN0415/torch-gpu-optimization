"""Compile the Triton histogram kernel without running on target GPUs."""

import csv
import sys

from triton import compile as compile_kernel
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from torch_gpu_optimization.probes.histogram_probe import tile_histogram


def main():
    writer = csv.writer(sys.stdout)
    writer.writerow(("target", "bins", "block", "warps", "shared_bytes", "cubin_bytes"))
    signature = {
        "labels": "*i64",
        "output": "*i32",
        "n": "i32",
        "stride": "i32",
        "bins": "constexpr",
        "block": "constexpr",
    }
    block = 2048
    for arch in (80, 86, 89, 90, 120):
        for bins in (64, 1024):
            source = ASTSource(tile_histogram, signature, constexprs={"bins": bins, "block": block})
            kernel = compile_kernel(source, target=GPUTarget("cuda", arch, 32))
            writer.writerow((f"sm_{arch}", bins, block, kernel.metadata.num_warps,
                             kernel.metadata.shared, len(kernel.asm["cubin"])))


if __name__ == "__main__":
    main()
