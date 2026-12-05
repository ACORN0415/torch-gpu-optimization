"""Add complete-product CUDA Graph timing to a pinned TileSpMM checkout."""

import argparse
from pathlib import Path
import shutil
import subprocess


PIN = "1985f7a89ba2b08b6ab5c10754be1ea7576743d7"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    args = parser.parse_args()
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=args.checkout, text=True
    ).strip()
    if revision != PIN:
        parser.error(f"expected TileSpMM {PIN}, got {revision}")
    path = args.checkout / "src/csr2tile.h"
    code = path.read_text()
    if "TILESPMM_MEASURE_PRODUCT" in code:
        parser.error("checkout is already instrumented")
    start = '    checkCuda(cudaEventRecord(start, cudaStreamLegacy), "cudaEventRecord");\n    for (int i = 0; i < BENCH_REPEAT; i++)\n    {\n'
    end = '\n    }\n    checkCuda(cudaEventRecord(stop, cudaStreamLegacy), "cudaEventRecord");\n    checkCuda(cudaEventSynchronize(stop), "cudaEventSynchronize");'
    if code.count(start) != 1:
        parser.error("expected an uninstrumented copy of the pinned upstream timing loop")
    head, remaining = code.split(start, 1)
    if end not in remaining:
        parser.error("could not identify the end of the pinned upstream timing loop")
    kernels, tail = remaining.split(end, 1)
    graph = (
        '    if (std::getenv("TILESPMM_MEASURE_PRODUCT") != nullptr) {\n'
        '        const cudaStream_t workers[3] = {stream64, stream16, stream8};\n'
        '        benchmark_product_graph(d_c, (size_t)row_padding * colB * sizeof(MAT_ANS_TYPE),\n'
        '                                workers, start, stop, BENCH_REPEAT, [&] {\n'
        f'{kernels}\n'
        '        });\n'
        '        if (raw_c != NULL) {\n'
        '            checkCuda(cudaMemcpy(raw_c, d_c, (size_t)rowA * colB * sizeof(MAT_ANS_TYPE),\n'
        '                                 cudaMemcpyDeviceToHost), "check timed product");\n'
        '            puts("TileSpMM complete-product graph output copied for validation.");\n'
        '        }\n'
        '    } else {\n'
        f'{start}{kernels}{end}\n'
        '    }'
    )
    signature = "void call_tilespmm_cuda("
    if head.count(signature) != 1:
        parser.error("could not identify the TileSpMM launcher")
    head = head.replace(signature, '#include "tilespmm_product_graph.cuh"\n\n' + signature)
    helper = Path(__file__).with_name("tilespmm_product_graph.cuh")
    shutil.copyfile(helper, path.with_name(helper.name))
    path.write_text(head + graph + tail)


if __name__ == "__main__":
    main()
