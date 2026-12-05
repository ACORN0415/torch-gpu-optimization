"""Measure trimmed Tensor Core K tiles on the same sparse row assignments."""

import argparse
import csv
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.spmm.sparse_spmm_balance import make_spmm_work_order
from torch_gpu_optimization.sparse.spmm.sparse_spmm_cusparse import CUSPARSE_METHODS, cusparse_spmm, cusparse_version
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import bucket_spmm_tile_k, group_empty_spmm_rows, hybrid_spmm, make_spmm_tiles, prepare_spmm_weights
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


FIXTURES = ("shared32", "mixed-k", "bcsstk17.tar.gz", "ca-GrQc.txt.gz", "email-Eu-core.txt.gz", "ca-HepTh.txt.gz")
EXTRA_FIXTURES = ("wiki-Vote.txt.gz",)
METHODS = {
    f"{layout}-{source}-w{warps}-n{channels}": (layout, source, warps, channels)
    for layout in ("fixed", "bucket") for source in ("gather", "prepared")
    for warps, channels in ((2, 64), (4, 32), (4, 64))
}
BALANCE_METHODS = {
    f"bucket-{source}-{strategy}-w{warps}-n64": ("bucket", source, warps, 64, strategy)
    for strategy in ("heavy-first", "interleave")
    for source, warps in (("gather", 4), ("prepared", 2))
}
AVAILABLE_METHODS = tuple(sorted(set(METHODS).union(BALANCE_METHODS, CUSPARSE_METHODS, ("csr",))))
CALLS = 16


def fixture(name, matrix_dir, synthetic_shape=(8192, 8192)):
    if name not in ("shared32", "mixed-k"):
        offsets, columns, _, shape = load_matrix(matrix_dir / name)
        return offsets, columns, shape
    m, n = synthetic_shape
    arrays = []
    degrees = []
    for group in range((m + 15) // 16):
        neighborhood = 32 if name == "shared32" else (16, 32, 64, 32)[group % 4]
        degree = 3 * neighborhood // 4
        base = (group * 67) % (n - 16 * degree)
        local = np.arange(degree, dtype=np.int32)
        for row in range(min(16, m - group * 16)):
            cols = (local + row) % neighborhood if group % 8 else local + row * degree
            arrays.append(np.sort(cols) + base)
            degrees.append(degree)
    counts = np.asarray(degrees, dtype=np.int32)
    offsets = np.r_[np.int32(0), np.cumsum(counts, dtype=np.int32)]
    return torch.from_numpy(offsets), torch.from_numpy(np.concatenate(arrays)), (m, n)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--case", type=int, choices=range(len(FIXTURES) + len(EXTRA_FIXTURES)))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--synthetic-shape", type=int, nargs=2, default=(8192, 8192), metavar=("ROWS", "COLS"))
    parser.add_argument("--methods", nargs="+", choices=AVAILABLE_METHODS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=AVAILABLE_METHODS)
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or (args.profile and args.case is None):
        parser.error("select --out or --case with --profile")
    if args.width < 1:
        parser.error("select a positive output width")
    if args.synthetic_shape[0] < 1 or args.synthetic_shape[1] < 769:
        parser.error("synthetic shapes require at least one row and 769 columns")
    if args.profile and args.methods:
        parser.error("select --methods for timing runs")
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    rng = random.Random(args.seed)
    requested = (args.profile,) if args.profile else args.methods or tuple(METHODS) + ("csr",)
    if any(method in CUSPARSE_METHODS for method in requested):
        print(f"cuSPARSE version {cusparse_version()}", flush=True)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    cases = range(len(FIXTURES)) if args.case is None else (args.case,)
    rows = []
    for case in cases:
        with ExitStack() as resources:
            rows.extend(benchmark_case(args, case, requested, dtype, rng, resources))
    if args.profile:
        return
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def benchmark_case(args, case, requested, dtype, rng, resources):
    rows = []
    name = (*FIXTURES, *EXTRA_FIXTURES)[case]
    offsets, cols, shape = fixture(name, args.matrix_dir, args.synthetic_shape)
    start = perf_counter_ns()
    fixed = group_empty_spmm_rows(offsets, make_spmm_tiles(
        offsets, cols, minimum=0.125, cluster=case >= 2, compact=True))
    fixed_ms = (perf_counter_ns() - start) / 1e6
    start = perf_counter_ns()
    bucket = bucket_spmm_tile_k(fixed)
    bucket_extra_ms = (perf_counter_ns() - start) / 1e6
    schedules = {}
    for strategy in dict.fromkeys(BALANCE_METHODS[name][-1] for name in requested if name in BALANCE_METHODS):
        started = perf_counter_ns()
        order = make_spmm_work_order(offsets, bucket, strategy=strategy).to("cuda")
        torch.cuda.synchronize()
        schedules[strategy] = (order, (perf_counter_ns() - started) / 1e6)
    width_counts = (bucket.count16, bucket.count32, len(fixed.bases) - bucket.count16 - bucket.count32)
    csr = fixed._replace(bases=fixed.bases[:0], neighbors=fixed.neighbors[:0], mapping=fixed.mapping[:0],
                         tile_rows=fixed.tile_rows[:0], residual=torch.arange(shape[0], dtype=torch.int32),
                         empty_rows=fixed.empty_rows[:0]).to("cuda")
    offsets, cols = offsets.cuda(), cols.cuda()
    values = torch.randn(len(cols), device="cuda", dtype=dtype)
    dense = torch.randn((shape[1], args.width), device="cuda", dtype=dtype)
    fixed, bucket = fixed.to("cuda"), bucket.to("cuda")
    plans = {("fixed", "gather"): fixed, ("bucket", "gather"): bucket}
    plans.update({(layout, "prepared"): prepare_spmm_weights(offsets, values, candidate)
                  for (layout, _), candidate in tuple(plans.items())})
    target = torch.empty((shape[0], args.width), device="cuda", dtype=torch.float32)
    run = partial(hybrid_spmm, offsets, cols, values, dense, out=target, small_tail=True)
    functions, metadata = {}, {}
    library_metadata = {}
    for method in requested:
        if method in CUSPARSE_METHODS:
            torch.cuda.synchronize()
            started = perf_counter_ns()
            functions[method], workspace_bytes = resources.enter_context(
                cusparse_spmm(method, offsets, cols, values, dense, target)
            )
            torch.cuda.synchronize()
            library_metadata[method] = (workspace_bytes, (perf_counter_ns() - started) / 1e6)
            continue
        if method == "csr":
            functions[method] = partial(run, csr, num_warps=2)
            metadata[method] = ("csr", csr, None, 0)
            continue
        if method in BALANCE_METHODS:
            layout, source, warps, channels, strategy = BALANCE_METHODS[method]
            order, order_ms = schedules[strategy]
        else:
            layout, source, warps, channels = METHODS[method]
            order, order_ms = None, 0
        plan = plans[layout, source]
        functions[method] = partial(run, plan, num_warps=warps, block_n=channels, work_order=order)
        metadata[method] = (layout, plan, order, order_ms)
    if args.profile:
        chosen = functions[args.profile]
        chosen()
        torch.cuda.synchronize()
        profile(chosen, True)
        return rows
    matrix = torch.sparse_csr_tensor(offsets, cols, values.double(), size=shape, check_invariants=True)
    reference = (matrix @ dense.double()).float()
    graphs, max_errors = {}, {}
    for method, function in functions.items():
        target.fill_(float("nan"))
        actual = function()
        torch.testing.assert_close(actual, reference, atol=2e-4, rtol=3e-5)
        max_errors[method] = (actual - reference).abs().max().item()
        graphs[method], _ = capture(lambda: repeat(function, CALLS))
    dense.neg_()
    for graph in graphs.values():
        target.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(target, -reference, atol=2e-4, rtol=3e-5)
    torch.cuda.synchronize()
    names = list(functions)
    events = {name: [] for name in names}
    for _ in range(9):
        rng.shuffle(names)
        for method in names:
            events[method].append(timed_replay(graphs[method], CALLS))
    for method, samples in events.items():
        if method in library_metadata:
            plan_bytes, library_prep_ms = library_metadata[method]
            counts = (0, 0, 0)
            residual = shape[0]
            empty = order_bytes = order_ms = 0
        else:
            layout, plan, order, order_ms = metadata[method]
            tensors = plan.tiles if layout == "bucket" else plan
            counts = width_counts if layout == "bucket" else (0, 0, len(tensors.bases))
            order_bytes = order.nbytes if order is not None else 0
            plan_bytes = sum(t.nbytes for t in tensors) + order_bytes
            residual, empty = len(tensors.residual), len(tensors.empty_rows)
            library_prep_ms = 0
        rows.append(dict(matrix=name, width=args.width, dtype=args.dtype, seed=args.seed, rows=shape[0], cols=shape[1],
                         nnz=values.numel(), method=method, tiles16=counts[0], tiles32=counts[1],
                         tiles64=counts[2], residual=residual, empty=empty,
                         bytes=plan_bytes, library_prep_ms=library_prep_ms, work_order_bytes=order_bytes,
                         work_order_prep_ms=order_ms, k_bucket_prep_ms=bucket_extra_ms,
                         fixed_prep_ms=fixed_ms, max_abs_error=max_errors[method],
                         graph_us=median(samples), rounds_us=" ".join(f"{v:.5f}" for v in samples)))
    return rows


if __name__ == "__main__":
    main()
