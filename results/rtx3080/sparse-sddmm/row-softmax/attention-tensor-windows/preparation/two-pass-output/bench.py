"""Measure direct caller output in the two-pass CSR attention fallback."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median

import torch
import triton

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import (
    csr_row_softmax, make_row_buckets, sampled_csr_attention, sampled_csr_softmax,
)
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import sampled_dot_csr
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_producer_bench import peak_bytes
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm import csr_spmm
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def check_spmm_output():
    offsets = torch.tensor([0, 1, 1, 2], device="cuda", dtype=torch.int32)
    columns = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    values = torch.ones(2, device="cuda")
    dense = torch.randn((3, 7), device="cuda")
    active = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    empty = torch.tensor([1], device="cuda", dtype=torch.int32)
    segments = torch.tensor([[0, 0], [2, 1]], device="cuda", dtype=torch.int32)
    for options in (dict(active_rows=active), dict(active_rows=active, empty_rows=empty, fuse_empty=True),
                    dict(segments=segments, segment_size=32)):
        out = torch.full_like(dense, float("nan"))
        assert csr_spmm(offsets, columns, values, dense, out=out, **options) is out
        torch.testing.assert_close(out, csr_spmm(offsets, columns, values, dense, **options), atol=0, rtol=0)
    try:
        csr_spmm(offsets, columns, values, dense, out=dense)
    except ValueError:
        return
    raise AssertionError("Accepted a CSR SpMM output that aliases the dense input")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--compare-softmax-storage", action="store_true",
                        help="Compare separate and reused score storage with the caller output held fixed")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--profile", choices=("copy", "direct", "separate", "inplace"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    check_spmm_output()
    offsets, columns, _, shape = load_matrix(args.matrix)
    plan = make_row_buckets(offsets).to("cuda")
    assert triton.next_power_of_2(plan.max_degree) * 128 > 32768
    offsets, columns = offsets.cuda(), columns.cuda()
    q, k, v = (torch.randn((rows, width), device="cuda", dtype=torch.bfloat16) * 0.5
               for rows, width in ((shape[0], 79), (shape[1], 79), (shape[1], 67)))
    compare_storage = args.compare_softmax_storage or args.profile in ("separate", "inplace")

    def separate_probabilities():
        return csr_row_softmax(sampled_dot_csr(q, k, offsets, columns), offsets, plan.max_degree,
                               scale=q.shape[1] ** -0.5)

    if compare_storage:
        torch.testing.assert_close(sampled_csr_softmax(q, k, offsets, columns, plan.max_degree),
                                   separate_probabilities(), atol=0, rtol=0)

    def attention(out=None, *, dtype):
        return sampled_csr_attention(q, k, v, offsets, columns, plan, rows_per_cta=4,
                                     block_v=64, output_dtype=dtype, out=out)

    records = []
    for dtype in ((torch.float32,) if args.profile else (torch.float32, torch.bfloat16)):
        target = torch.full((shape[0], 67), float("nan"), device="cuda", dtype=dtype)

        def old():
            return target.copy_(attention(dtype=dtype))

        def direct():
            return attention(target, dtype=dtype)

        def separate():
            return csr_spmm(offsets, columns, separate_probabilities(), v, output_dtype=dtype, out=target)

        baseline = separate if compare_storage else old
        expected = baseline().clone()
        target.fill_(float("nan"))
        assert direct() is target
        torch.testing.assert_close(target, expected, atol=0, rtol=0)
        methods = {"separate": separate, "inplace": direct} if compare_storage else {"copy": old, "direct": direct}
        peaks, reservations, graphs = {}, {}, {}
        order = random.Random(args.seed)
        for name in order.sample(list(methods), len(methods)):
            run = methods[name]
            peaks[name] = peak_bytes(run)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            before = torch.cuda.memory_reserved()
            graphs[name], result = capture(lambda: repeat(run, 32))
            assert result is target
            reservations[name] = torch.cuda.memory_reserved() - before

        if args.profile:
            profile_graph(graphs[args.profile])
            return

        q.neg_()
        expected = attention(dtype=dtype)
        for graph in graphs.values():
            target.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(target, expected, atol=0, rtol=0)
        timings = {name: [] for name in methods}
        for _ in range(11):
            for name in order.sample(list(methods), len(methods)):
                timings[name].append(timed_replay(graphs[name], 32))
        for name in methods:
            records.append((args.matrix.name, args.seed, str(dtype), name, plan.max_degree,
                            target.nbytes, peaks[name], reservations[name], round(median(timings[name]), 3)))
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("matrix", "seed", "dtype", "method", "max_degree", "output_bytes",
                         "peak_extra_bytes", "graph_reserved_bytes", "graph_us"))
        writer.writerows(records)


if __name__ == "__main__":
    main()
