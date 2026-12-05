"""Compare the fused hybrid fill with a separate contiguous-run kernel."""

import argparse
import csv
from functools import partial
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.spmm.sparse_spmm_empty_runs import (
    _with_empty_rows, bind_empty_run_hybrid_spmm, empty_run_hybrid_spmm, make_empty_run_fill_plan,
)
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (
    bucket_spmm_tile_k, hybrid_spmm, make_spmm_tiles, pack_spmm_residual_rows, prepare_spmm_weights,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


SYNTHETIC = ("tail", "runs", "dispersed")


def synthetic(name, rows, columns):
    m = np.arange(rows)
    layout = {"tail": m < rows // 4, "runs": m % 64 < 16, "dispersed": m % 4 == 0}[name]
    active = np.zeros(rows, dtype=bool)
    active[np.flatnonzero(layout)[:rows // 4]] = True
    degree = min(16, columns)
    offsets = np.r_[np.int32(0), np.cumsum(active * degree, dtype=np.int32)]
    starts = (np.arange(active.sum()) // 16 * 29) % max(1, columns - degree + 1)
    cols = np.asarray(starts[:, None] + np.arange(degree), dtype=np.int32).reshape(-1)
    return torch.from_numpy(offsets), torch.from_numpy(cols), (rows, columns)


def timed_eager(fn, calls):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    repeat(fn, calls)
    torch.cuda.synchronize()
    return (perf_counter_ns() - start) / (1000 * calls)


def fill_torch_span(inputs, span, settings):
    target = settings["out"]
    out = target if span == (0, target.numel()) else hybrid_spmm(*inputs, **settings)
    out.view(-1)[slice(*span)].zero_()
    return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", nargs="+", default=SYNTHETIC)
    parser.add_argument("--matrix-dir", type=Path, default=Path("."))
    parser.add_argument("--shape", type=int, nargs=2, default=(65536, 32768))
    parser.add_argument("--widths", type=int, nargs="+", default=(64, 67, 128))
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--min-run", type=int, default=8)
    parser.add_argument("--blocks", type=int, nargs="+", choices=(1024, 2048, 4096), default=(2048, 4096))
    parser.add_argument("--compare-compact-bounds", action="store_true")
    parser.add_argument("--input-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--output-dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", help="Profile the named method for a single matrix, width and seed")
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select output CSV or a single method to profile")
    if args.profile and any(len(x) != 1 for x in (args.matrices, args.widths, args.seeds)):
        parser.error("select one matrix, width and seed to profile")
    if min(*args.shape, *args.widths, args.rounds, args.calls) < 1 or args.min_run < 2:
        parser.error("require positive shape, width, batch and round count, and a minimum run of at least two")
    torch.set_num_threads(2)
    dtypes = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    input_dtype, output_dtype = dtypes[args.input_dtype], dtypes[args.output_dtype]
    records = []
    for name in args.matrices:
        if name in SYNTHETIC:
            offsets_cpu, cols_cpu, shape = synthetic(name, *args.shape)
        else:
            offsets_cpu, cols_cpu, _, shape = load_matrix(args.matrix_dir / name)
        base = make_spmm_tiles(offsets_cpu, cols_cpu, minimum=0.125, cluster=True, compact=True)
        cpu_plan = bucket_spmm_tile_k(pack_spmm_residual_rows(offsets_cpu, base))
        offsets, cols, plan = offsets_cpu.cuda(), cols_cpu.cuda(), cpu_plan.to("cuda")
        for width in args.widths:
            torch.cuda.synchronize()
            fill_plans = {}
            for block in args.blocks:
                for compact in ((False, True) if args.compare_compact_bounds else (False,)):
                    start = perf_counter_ns()
                    host_fill = make_empty_run_fill_plan(
                        offsets_cpu, cpu_plan, width, min_run_rows=args.min_run, block_elems=block,
                        compact_bounds=compact,
                    )
                    if compact and host_fill.bounds.dtype != torch.int32:
                        continue
                    candidate = host_fill.to("cuda")
                    torch.cuda.synchronize()
                    prep_ms = (perf_counter_ns() - start) / 1e6
                    span = (int(host_fill.bounds[0, 0]), int(host_fill.bounds[-1, 1])) if host_fill.run_count == 1 else None
                    suffix = f"{block}-int32" if compact else str(block)
                    fill_plans[suffix] = (candidate, prep_ms, span)
            for seed in args.seeds:
                torch.manual_seed(seed)
                values = torch.randn(cols.numel(), device="cuda", dtype=input_dtype)
                dense = torch.randn((shape[1], width), device="cuda", dtype=input_dtype)
                target = torch.empty((shape[0], width), device="cuda", dtype=output_dtype)
                prepared = prepare_spmm_weights(offsets, values, plan)
                inputs = (offsets, cols, values, dense, prepared)
                opts = dict(small_tail=True, out=target, output_dtype=output_dtype)
                methods, metadata = {}, {}
                bind_us = {}
                empty_count = next(iter(fill_plans.values()))[0].empty_rows
                for launch, warps in (("fused", (2, None)), ("split", (4, 1))):
                    settings = dict(num_warps=warps[0], residual_warps=warps[1], **opts)
                    label = f"{launch}-grouped"
                    methods[label] = partial(hybrid_spmm, *inputs, **settings)
                    metadata[label] = (0, 0, 0, 0, empty_count * 4, 0, 0.0)
                    for suffix, (candidate, prep_ms, span) in fill_plans.items():
                        block = candidate.block_elems
                        label = f"{launch}-run-{suffix}"
                        methods[label] = partial(empty_run_hybrid_spmm, *inputs, candidate, **settings)
                        bytes_read = candidate.scattered_rows.nbytes + candidate.bounds.nbytes
                        metadata[label] = (block, candidate.run_count, candidate.run_rows, candidate.bounds.shape[0],
                                           bytes_read, bytes_read if candidate.bounds.numel() else 0, prep_ms)
                        if launch == "fused":
                            grid_label = f"fused-grid-{suffix}"
                            methods[grid_label] = partial(empty_run_hybrid_spmm, *inputs, candidate,
                                                          fuse_run_fill=True, **settings)
                            metadata[grid_label] = metadata[label]
                            bound_label = f"fused-bound-grid-{suffix}"
                            started = perf_counter_ns()
                            methods[bound_label] = bind_empty_run_hybrid_spmm(
                                *inputs, candidate, fuse_run_fill=True, **settings,
                            )
                            bind_us[bound_label] = (perf_counter_ns() - started) / 1e3
                            metadata[bound_label] = metadata[label]
                            if span is not None and "fused-torch-span" not in methods:
                                reduced = _with_empty_rows(prepared, candidate.scattered_rows)
                                methods["fused-torch-span"] = partial(fill_torch_span, (*inputs[:-1], reduced),
                                                                       span, settings)
                                meta_bytes = candidate.scattered_rows.nbytes
                                metadata["fused-torch-span"] = (0, 1, candidate.run_rows, 0,
                                                                 meta_bytes, meta_bytes, prep_ms)
                if args.profile:
                    if args.profile not in methods:
                        parser.error(f"select a method from {', '.join(methods)}")
                    fn = methods[args.profile]
                    fn()
                    torch.cuda.synchronize()
                    profile(fn, True)
                    return
                controls = ("fused", "split")
                references = {mode: methods[f"{mode}-grouped"]().clone() for mode in controls}
                graphs = {}
                for name_method, fn in methods.items():
                    target.fill_(float("nan"))
                    torch.testing.assert_close(fn(), references[name_method.split("-", 1)[0]], atol=0.0, rtol=0.0)
                    graphs[name_method], _ = capture(lambda: repeat(fn, args.calls))
                dense.neg_()
                references = {mode: methods[f"{mode}-grouped"]().clone() for mode in controls}
                for name_method, graph in graphs.items():
                    target.fill_(float("nan"))
                    graph.replay()
                    torch.testing.assert_close(target, references[name_method.split("-", 1)[0]], atol=0.0, rtol=0.0)
                names = list(methods)
                rng = random.Random(seed)
                for clock in ("graph-gpu", "eager-wall"):
                    samples = {method: [] for method in methods}
                    for _ in range(args.rounds):
                        rng.shuffle(names)
                        for method in names:
                            time = (timed_replay(graphs[method], args.calls) if clock == "graph-gpu"
                                    else timed_eager(methods[method], args.calls))
                            samples[method].append(time)
                    for method, times in samples.items():
                        block, runs, covered, blocks, plan_bytes, extra_bytes, prep_ms = metadata[method]
                        records.append(dict(matrix=name, rows=shape[0], columns=shape[1], nnz=cols.numel(),
                                            width=width, seed=seed, input_dtype=args.input_dtype,
                                            output_dtype=args.output_dtype, method=method, clock=clock,
                                            empty_rows=empty_count, block_elements=block, long_runs=runs,
                                            rows_in_runs=covered, run_tiles=blocks, fill_metadata_bytes=plan_bytes,
                                            extra_device_fill_bytes=extra_bytes,
                                            extra_plan_ms=prep_ms, bind_us=bind_us.get(method, 0.0), median_us=median(times),
                                            rounds_us=" ".join(f"{time:.5f}" for time in times)))
                print(f"{name} {shape[0]}x{shape[1]} N={width} {args.input_dtype} seed={seed} complete", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
