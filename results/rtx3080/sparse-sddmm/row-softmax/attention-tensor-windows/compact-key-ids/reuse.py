"""Measure one plan build and a batch of eager attention calls."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import torch

from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan, sampled_csr_attention_hybrid
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import make_row_buckets, sampled_csr_attention
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(4241 + args.phase)
    offsets, columns, _, (rows, keys) = load_matrix(args.matrix)
    q, k, v = [torch.randn((n, 64), device="cuda", dtype=torch.bfloat16) for n in (rows, keys, keys)]

    def packed():
        plan = make_row_buckets(offsets).to("cuda")
        empty = torch.nonzero(offsets.diff() == 0).flatten().int().cuda()
        off, cols = offsets.cuda(), columns.cuda()

        def run():
            return sampled_csr_attention(q, k, v, off, cols, plan, empty_rows=empty,
                                         num_warps=4, rows_per_cta=4, pack_degree=32, block_v=64)
        return run

    def compact():
        plan = make_attention_window_plan(offsets, columns, (rows, keys), key_tile=128, compact_keys=True).to("cuda")

        def run():
            return sampled_csr_attention_hybrid(q, k, v, plan, single_launch=True, remainder_warps=4)
        return run

    torch.testing.assert_close(packed()(), compact()(), atol=4e-5, rtol=2e-5)
    builders = (("packed", packed), ("compact", compact))
    if args.phase % 2 == 0:
        builders = tuple(reversed(builders))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("phase", "calls", "method", "setup_us", "batch_us", "total_us"))
        for calls in (512, 2048, 4096):
            for name, build in builders:
                torch.cuda.synchronize()
                start = perf_counter()
                run = build()
                torch.cuda.synchronize()
                prepared = perf_counter()
                for _ in range(calls):
                    run()
                torch.cuda.synchronize()
                done = perf_counter()
                writer.writerow((args.phase, calls, name, *((x * 1e6) for x in
                                (prepared - start, done - prepared, done - start))))
                del run


if __name__ == "__main__":
    main()
