"""Benchmark selective CSR row splitting against combined hybrid and cuSPARSE."""

import argparse
import csv
from contextlib import ExitStack
from functools import partial
import hashlib
import json
from pathlib import Path
import random
import subprocess
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from torch_gpu_optimization._paths import REPO_ROOT

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.spmm.sparse_spmm_balance import make_spmm_work_order
from torch_gpu_optimization.sparse.spmm.sparse_spmm_cusparse import CUSPARSE_METHODS, cusparse_spmm, cusparse_version
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (
    bucket_spmm_tile_k, hybrid_spmm, make_spmm_tiles, pack_spmm_residual_rows, prepare_spmm_weights,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm_long_rows import long_row_hybrid_spmm, make_long_row_spmm_plan
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def synthetic(kind, rows, columns):
    degrees = np.full(rows, min(24, columns), dtype=np.int32)
    degrees[1::31] = 0
    degrees[2::13] = min(4, columns)
    if kind == "skewed":
        hubs = np.arange(0, rows, max(1, rows // 8))
        degrees[hubs] = np.minimum(columns, np.resize([512, 1025, 2048, 4099], len(hubs)))
    offsets = np.r_[np.int32(0), np.cumsum(degrees, dtype=np.int32)]
    cols = np.concatenate([
        np.sort((np.arange(degree, dtype=np.int32) + 23 * (row // 16)) % columns)
        for row, degree in enumerate(degrees)
    ])
    return torch.from_numpy(offsets), torch.from_numpy(cols), (rows, columns)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", nargs="+", default=("uniform", "skewed"))
    parser.add_argument("--matrix-dir", type=Path, default=Path("."))
    parser.add_argument("--shape", nargs=2, type=int, default=(2048, 8192))
    parser.add_argument("--widths", nargs="+", type=int, default=(32, 67, 128))
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--threshold", type=int, default=512)
    parser.add_argument("--segment-sizes", nargs="+", type=int, choices=(32, 64, 128, 256), default=(64, 128, 256))
    parser.add_argument("--segment-warps", nargs="+", type=int, choices=(1, 2, 4), default=(2,))
    parser.add_argument("--wide-k", nargs="+", type=int, choices=(16, 32, 64), default=(16, 32, 64))
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", type=str, help="Method name. Select a single matrix, width, and seed.")
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select an output CSV or a single profiled method")
    if args.profile and any(len(x) != 1 for x in (args.matrices, args.widths, args.seeds)):
        parser.error("select one matrix, width, and seed for profiling")
    if min(*args.shape, *args.widths, args.rounds, args.calls, args.threshold) < 1:
        parser.error("shape, widths, rounds, calls, and threshold must be positive")

    torch.set_num_threads(2)
    torch.empty(1, device="cuda")
    print(f"cuSPARSE version {cusparse_version()}", flush=True)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    records = []
    for name in args.matrices:
        if name in ("uniform", "skewed"):
            offsets_cpu, cols_cpu, shape = synthetic(name, *args.shape)
        else:
            offsets_cpu, cols_cpu, _, shape = load_matrix(args.matrix_dir / name)
        base = make_spmm_tiles(offsets_cpu, cols_cpu, minimum=0.125, cluster=True, compact=True)
        packed = pack_spmm_residual_rows(offsets_cpu, base, max_short=8)
        cpu_plan = bucket_spmm_tile_k(packed)
        offsets, cols, plan = offsets_cpu.cuda(), cols_cpu.cuda(), cpu_plan.to("cuda")
        order = make_spmm_work_order(offsets_cpu, cpu_plan, strategy="heavy-first").cuda()
        long_plans = {}
        for segment in args.segment_sizes:
            torch.cuda.synchronize()
            start = perf_counter_ns()
            long_plan = make_long_row_spmm_plan(offsets_cpu, cpu_plan, segment_size=segment,
                                               min_degree=args.threshold).to("cuda")
            torch.cuda.synchronize()
            long_plans[segment] = (long_plan, (perf_counter_ns() - start) / 1e6)

        for width in args.widths:
            for seed in args.seeds:
                with ExitStack() as library:
                    torch.manual_seed(seed)
                    values = torch.randn(len(cols), device="cuda", dtype=dtype)
                    dense = torch.randn((shape[1], width), device="cuda", dtype=dtype)
                    target = torch.empty((shape[0], width), device="cuda", dtype=torch.float32)
                    prepared = prepare_spmm_weights(offsets, values, plan)
                    run = partial(hybrid_spmm, offsets, cols, values, dense, prepared,
                                  small_tail=True, out=target)
                    methods = {
                        "combined-w2": partial(run, num_warps=2),
                        "combined-w4": partial(run, num_warps=4),
                        "heavy-first-w2": partial(run, num_warps=2, work_order=order),
                        **{
                            f"wide-k{k}": partial(run, num_warps=2, long_row_block_k=k,
                                                    long_row_min_degree=max(k, args.threshold))
                            for k in args.wide_k
                        },
                    }
                    stats = {}
                    for method in CUSPARSE_METHODS:
                        if args.profile and args.profile != method:
                            continue
                        torch.cuda.synchronize()
                        start = perf_counter_ns()
                        methods[method], workspace = library.enter_context(
                            cusparse_spmm(method, offsets, cols, values, dense, target)
                        )
                        torch.cuda.synchronize()
                        prep_ms = (perf_counter_ns() - start) / 1e6
                        stats[method] = (0, 0, 0, 0, 0, workspace, prep_ms)
                    for segment, (long_plan, prep_ms) in long_plans.items():
                        enabled = long_plan.uses_segments(width)
                        if not enabled:
                            continue
                        scratch = target.new_empty((long_plan.segments.shape[0], width), dtype=torch.float32)
                        for warps in args.segment_warps:
                            method = f"segment-s{segment}-w{warps}"
                            methods[method] = partial(
                                long_row_hybrid_spmm, offsets, cols, values, dense, prepared, long_plan,
                                small_tail=True, out=target, workspace=scratch,
                                num_warps=2, segment_warps=warps,
                            )
                            stats[method] = (segment, warps, long_plan.row_segments.shape[0] - 1, long_plan.segments.shape[0],
                                             sum(t.nbytes for t in long_plan[:3]), scratch.nbytes, prep_ms)
                    if args.profile:
                        if args.profile not in methods:
                            parser.error(f"{args.profile} unavailable for this input. Choose from {', '.join(methods)}")
                        fn = methods[args.profile]
                        fn()
                        torch.cuda.synchronize()
                        profile(fn, True)
                        return
                    csr64 = torch.sparse_csr_tensor(offsets, cols, values.double(), size=shape, check_invariants=True)
                    reference = (csr64 @ dense.double()).float()
                    tolerance = dict(rtol=3e-5, atol=2e-4)
                    graphs, errors = {}, {}
                    for method, fn in methods.items():
                        target.fill_(float("nan"))
                        torch.testing.assert_close(fn(), reference, **tolerance)
                        errors[method] = (target - reference).abs().max().item()
                        graphs[method], _ = capture(lambda: repeat(fn, args.calls))
                    dense.neg_()
                    for graph in graphs.values():
                        target.fill_(float("nan"))
                        graph.replay()
                        torch.testing.assert_close(target, -reference, **tolerance)
                    names = list(methods)
                    rng = random.Random(seed)
                    times = {method: [] for method in names}
                    for _ in range(args.rounds):
                        rng.shuffle(names)
                        for method in names:
                            times[method].append(timed_replay(graphs[method], args.calls))
                    max_degree = next(iter(long_plans.values()))[0].longest_degree
                    for method, samples in times.items():
                        segment, warps, long_count, pieces, metadata, workspace, prepare_ms = stats.get(method, (0,) * 7)
                        records.append(dict(matrix=name, rows=shape[0], cols=shape[1], nnz=cols.numel(),
                                            width=width, seed=seed, dtype=args.dtype, method=method,
                                            max_residual_degree=max_degree, segment_size=segment, segment_warps=warps,
                                            split_rows=long_count, segments=pieces, extra_metadata_bytes=metadata,
                                            workspace_bytes=workspace, preparation_ms=prepare_ms,
                                            max_abs_error=errors[method], graph_us=median(samples),
                                            rounds_us=" ".join(f"{v:.5f}" for v in samples)))
                    print(f"{name} {shape[0]}x{shape[1]} N={width} {args.dtype} seed={seed} complete", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

    package = Path("src/torch_gpu_optimization")
    spmm = package / "sparse/spmm"
    sources = (
        spmm / "sparse_spmm.py",
        spmm / "sparse_spmm_hybrid.py",
        spmm / "sparse_spmm_long_rows.py",
        spmm / "benchmarks/sparse_spmm_long_rows_bench.py",
        spmm / "sparse_spmm_cusparse.py",
        spmm / "sparse_spmm_balance.py",
        spmm / "benchmarks/sparse_spmm_locality_bench.py",
        package / "linear/benchmarks/linear_gemv_reducer_bench.py",
        package / "sparse/weights/benchmarks/sparse_weight_residual_tune.py",
    )
    metadata = {
        "gpu": torch.cuda.get_device_name(),
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                           "--format=csv,noheader"], text=True).splitlines(),
        "torch": str(torch.__version__),
        "cusparse_version": cusparse_version(),
        "source_sha256": {path.as_posix(): hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()
                          for path in sources},
        "matrix_sha256": {name: hashlib.sha256((args.matrix_dir / name).read_bytes()).hexdigest()
                          for name in args.matrices if name not in ("uniform", "skewed")},
        "arguments": {key: value for key, value in vars(args).items() if key not in ("out", "matrix_dir")},
    }
    args.out.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
