"""Compare fixed COO edge chunks with existing CSR SpMM at small feature widths."""

import argparse
from contextlib import ExitStack
import csv
from functools import partial
from itertools import product
from pathlib import Path
from time import perf_counter_ns
import random

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_natural_bench import sample_case
from torch_gpu_optimization.sparse.spmm.sparse_spmm_cusparse import cusparse_spmm
from torch_gpu_optimization.sparse.spmm.sparse_spmm_edge_grid import (
    _launch_edge_grid_spmm, edge_grid_csr_spmm, make_edge_grid_spmm_rows,
)
from torch_gpu_optimization.sparse.spmm.sparse_spmm_packed import natural_csr_spmm


@triton.jit
def _join_row_segments(left_row, left_sum, right_row, right_sum):
    return right_row, tl.where(left_row == right_row, left_sum + right_sum, right_sum)


@triton.jit
def _coo_column(row_ids, columns, values, dense, out, nnz,
                WIDTH: tl.constexpr, BLOCK: tl.constexpr, MERGE: tl.constexpr):
    lane = tl.arange(0, BLOCK)
    edge = tl.program_id(0) * BLOCK + lane
    feature = tl.program_id(1)
    active = edge < nnz
    row = tl.load(row_ids + edge, active, 0).to(tl.int64)
    column = tl.load(columns + edge, active, 0).to(tl.int64)
    sparse_value = tl.load(values + edge, active, 0).to(tl.float32)
    feature_value = tl.load(dense + column * WIDTH + feature, active, 0).to(tl.float32)
    result = sparse_value * feature_value
    if MERGE:
        # With monotone CSR row IDs, matching scan endpoints imply a single row.
        _, result = tl.associative_scan((row, result), 0, _join_row_segments)
        following = tl.load(row_ids + edge + 1, edge + 1 < nnz, -1)
        active = active & ((lane == BLOCK - 1) | (following != row))
    tl.atomic_add(out + row * WIDTH + feature, result, active, sem="relaxed")


def edge_grid(row_ids, columns, values, dense, out, block, merge):
    out.zero_()
    if columns.numel():
        grid = triton.cdiv(columns.numel(), block), dense.shape[1]
        _coo_column[grid](row_ids, columns, values, dense, out, columns.numel(), dense.shape[1],
                          block, merge, num_warps=4)
    return out


def fixture(name):
    if name != "uniform-95":
        offsets, columns, _, shape = load_matrix(Path(name))
        return offsets, columns, shape
    size = 4096
    degree = round(0.05 * size)
    generator = torch.Generator().manual_seed(9301)
    start = torch.randint(size, (size, 1), generator=generator)
    stride = 2 * torch.randint(size // 2, (size, 1), generator=generator) + 1
    columns = ((start + stride * torch.arange(degree)) % size).sort(dim=1).values
    offsets = torch.arange(size + 1, dtype=torch.int32) * degree
    return offsets, columns.flatten().int(), (size, size)


NAMES = ("natural", "cusparse-alg2", "cusparse-alg3-prepared", "coo128", "coo256", "scan128", "scan256")
COMPACT_NAMES = ("compact128", "compact256", "ordered128", "ordered256")
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", nargs="+", required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=(1, 2, 4))
    parser.add_argument("--seeds", type=int, nargs="+", default=(53, 79, 107))
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--compare-compact", action="store_true")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile", choices=(*NAMES, *COMPACT_NAMES))
    args = parser.parse_args()
    if args.profile and any(len(items) != 1 for items in (args.fixtures, args.widths, args.seeds)):
        parser.error("profiling requires one fixture, width and seed")
    torch.set_num_threads(2)
    records = []
    rng = random.Random(10205)
    for matrix in args.fixtures:
        host_offsets, host_columns, shape = fixture(matrix)
        offsets, columns = host_offsets.cuda(), host_columns.cuda()
        start = perf_counter_ns()
        row_ids = torch.arange(shape[0], dtype=torch.int32).repeat_interleave(
            host_offsets.diff(), output_size=host_columns.numel()
        ).cuda()
        torch.cuda.synchronize()
        coo_setup = (perf_counter_ns() - start) / 1000
        layouts = {}
        if args.compare_compact or args.profile in COMPACT_NAMES:
            for block in (128, 256):
                start = perf_counter_ns()
                plan = make_edge_grid_spmm_rows(host_offsets, block=block).to(offsets.device)
                torch.cuda.synchronize()
                layouts[block] = plan, (perf_counter_ns() - start) / 1000
        for width, seed in product(args.widths, args.seeds):
            generator = torch.Generator(device="cuda").manual_seed(seed)
            dtype = DTYPES[args.dtype]
            values = torch.randn(columns.shape, device="cuda", dtype=dtype, generator=generator).mul_(0.25)
            dense = torch.randn((shape[1], width), device="cuda", dtype=dtype, generator=generator).mul_(0.25)
            out = torch.empty((shape[0], width), device="cuda", dtype=torch.float32)
            expected = torch.sparse.mm(torch.sparse_csr_tensor(offsets, columns, values.double(), size=shape),
                                       dense.double())
            with ExitStack() as resources:
                methods = {"natural": (partial(natural_csr_spmm, offsets, columns, values, dense, out=out), 0, 0)}
                for name in ("cusparse-alg2", "cusparse-alg3-prepared"):
                    start = perf_counter_ns()
                    run, workspace = resources.enter_context(cusparse_spmm(name, offsets, columns, values, dense, out))
                    torch.cuda.synchronize()
                    methods[name] = run, workspace, (perf_counter_ns() - start) / 1000
                for block, merge in product((128, 256), (False, True)):
                    name = f"{'scan' if merge else 'coo'}{block}"
                    methods[name] = (partial(edge_grid, row_ids, columns, values, dense, out, block, merge),
                                     row_ids.nbytes, coo_setup)
                for block, (plan, setup) in layouts.items():
                    compact = partial(_launch_edge_grid_spmm, plan, offsets, columns, values, dense, out, ordered=False)
                    ordered = partial(edge_grid_csr_spmm, offsets, columns, values, dense, plan, out=out)
                    if not args.profile:
                        initial = ordered().clone()
                        for _ in range(3):
                            out.fill_(float("nan"))
                            torch.testing.assert_close(ordered(), initial, atol=0, rtol=0)
                    methods[f"compact{block}"] = compact, sum(t.nbytes for t in plan[:3]), setup
                    methods[f"ordered{block}"] = ordered, sum(t.nbytes for t in plan[:5]), setup
                if args.profile:
                    methods = {args.profile: methods[args.profile]}
                for row in sample_case(methods, out, dense, expected, args, rng):
                    records.append(dict(matrix=Path(matrix).name, width=width, seed=seed, dtype=args.dtype,
                                        nnz=columns.numel(), rows=shape[0], inner=shape[1], **row))
            print(Path(matrix).name, width, seed, "FP64 and replay checked", flush=True)
    if args.out:
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
