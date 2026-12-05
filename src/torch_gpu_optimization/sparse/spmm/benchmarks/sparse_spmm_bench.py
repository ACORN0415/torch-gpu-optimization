"""Evaluate static CSR row splitting against PyTorch CUDA sparse.mm."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.sparse.spmm.sparse_spmm import csr_spmm, make_segment_plan


def matrix(rows, columns, pattern, seed):
    rng = torch.Generator().manual_seed(seed)
    degrees = ([16] * rows if pattern == "uniform" else
               [0 if i % 31 == 1 else 512 if i % 32 == 0 else 8 for i in range(rows)])
    degrees = [min(columns, d) for d in degrees]
    offsets = torch.tensor([0, *degrees], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    indices = torch.cat([torch.randperm(columns, generator=rng)[:d].sort().values for d in degrees]).int()
    values = torch.rand(len(indices), generator=rng) - 0.5
    return offsets, indices.cuda(), values.cuda()


def check_edges():
    counts = (0, 63, 64, 65, 127, 128, 129, 0)
    offsets_cpu = torch.tensor((0, *counts), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    offsets = offsets_cpu.cuda()
    cols = torch.cat([torch.arange(n, device="cuda", dtype=torch.int32) for n in counts])
    values = torch.randn(cols.numel(), device="cuda")
    dense = torch.randn((131, 137), device="cuda")
    csr = torch.sparse_csr_tensor(offsets, cols, values, size=(len(counts), dense.shape[0]),
                                  check_invariants=True)
    for long_only in (False, True):
        plan = make_segment_plan(offsets_cpu, 64, long_rows_only=long_only).cuda()
        def run():
            return csr_spmm(offsets, cols, values, dense, segments=plan, segment_size=64)
        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run()
        values.mul_(0.5)
        dense.add_(0.25)
        graph.replay()
        torch.testing.assert_close(actual, torch.sparse.mm(csr, dense), atol=0.0002, rtol=0.0002)
        was_enabled = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            torch.testing.assert_close(run(), csr_spmm(offsets, cols, values, dense), atol=0, rtol=0)
        finally:
            torch.use_deterministic_algorithms(was_enabled)
    reference = torch.sparse.mm(csr, dense)
    for k, warps in ROW_TILES.values():
        actual = csr_spmm(offsets, cols, values, dense, block_k=k, num_warps=warps)
        torch.testing.assert_close(actual, reference, atol=0.0002, rtol=0.0002)
    row_order = torch.arange(len(counts) - 1, -1, -1, device="cuda", dtype=torch.int32)
    expected = csr_spmm(offsets, cols, values, dense)
    ordered = csr_spmm(offsets, cols, values, dense, row_order=row_order)
    torch.testing.assert_close(ordered, expected, atol=0, rtol=0)
    active_rows = torch.tensor([i for i, count in enumerate(counts) if count], device="cuda", dtype=torch.int32)
    empty_rows = torch.tensor([i for i, count in enumerate(counts) if not count], device="cuda", dtype=torch.int32)
    for selection, fused in ((None, False), (empty_rows, False), (empty_rows, True)):
        compact = csr_spmm(offsets, cols, values, dense, active_rows=active_rows, empty_rows=selection, fuse_empty=fused)
        torch.testing.assert_close(compact, expected, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        torch.cuda.synchronize()
        with torch.cuda.graph(graph):
            compact = csr_spmm(offsets, cols, values, dense, active_rows=active_rows, empty_rows=selection, fuse_empty=fused)
        compact.fill_(float("nan"))
        dense.mul_(0.5)
        graph.replay()
        expected = csr_spmm(offsets, cols, values, dense)
        torch.testing.assert_close(compact, expected, atol=0, rtol=0)
    empty = torch.zeros(4, device="cuda", dtype=torch.int32)
    out = csr_spmm(empty, cols[:0], values[:0], dense)
    torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)
    compact_empty = csr_spmm(empty, cols[:0], values[:0], dense, active_rows=active_rows[:0])
    torch.testing.assert_close(compact_empty, out, atol=0, rtol=0)
    selective_empty = csr_spmm(empty, cols[:0], values[:0], dense, active_rows=active_rows[:0],
                               empty_rows=torch.arange(3, device="cuda", dtype=torch.int32), fuse_empty=True)
    torch.testing.assert_close(selective_empty, out, atol=0, rtol=0)
    all_active_offsets = offsets[1:-1]
    all_active = torch.arange(all_active_offsets.numel() - 1, device="cuda", dtype=torch.int32)
    all_active_result = csr_spmm(all_active_offsets, cols, values, dense, active_rows=all_active,
                                 empty_rows=all_active[:0], fuse_empty=True)
    torch.testing.assert_close(all_active_result, expected[1:-1], atol=0, rtol=0)
    # Append enough empty rows to span multiple initialization CTAs.
    extended_offsets = torch.cat((offsets, offsets[-1:].expand(17)))
    extended_empty = torch.cat((empty_rows, torch.arange(len(counts), len(counts) + 17,
                                                        device="cuda", dtype=torch.int32)))
    extended = csr_spmm(extended_offsets, cols, values, dense, active_rows=active_rows,
                        empty_rows=extended_empty, fuse_empty=True)
    torch.testing.assert_close(extended[:len(counts)], expected, atol=0, rtol=0)
    torch.testing.assert_close(extended[len(counts):], torch.zeros_like(extended[len(counts):]), atol=0, rtol=0)
    wide = csr_spmm(extended_offsets, cols, values, dense, active_rows=active_rows,
                    empty_rows=extended_empty, fuse_empty=True, block_n=128)
    torch.testing.assert_close(wide, extended, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(wide[extended_empty], extended[extended_empty], atol=0, rtol=0)
    print("Empty rows, segment boundaries, odd width, replay and deterministic fallback passed.", flush=True)


ROW_TILES = {f"row-k{k}-w{w}": (k, w) for k, w in ((8, 1), (8, 2), (16, 2), (16, 4), (32, 4))}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dimension", type=int, default=4096)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile-method", choices=("torch-csr", "triton-row", "triton-segment", "triton-hybrid", *ROW_TILES))
    parser.add_argument("--profile-pattern", choices=("uniform", "skewed"), default="skewed")
    parser.add_argument("--sweep-row-tiles", action="store_true")
    args = parser.parse_args()
    if args.dimension < 1:
        parser.error("--dimension must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    check_edges()
    size = args.dimension
    torch.set_num_threads(2)
    torch.manual_seed(424 + args.phase)
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                    dimension=size, phase=args.phase,
                    source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                        cwd=Path(__file__).resolve().parent, text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("pattern", "width", "nnz", "method", "clock", "repeat", "us", "metadata_bytes", "prepare_us"))
        for pattern in ((args.profile_pattern,) if args.profile_method else ("uniform", "skewed")):
            cpu_offsets, indices, values = matrix(size, size, pattern, 102 + args.phase)
            offsets = cpu_offsets.cuda()
            csr = torch.sparse_csr_tensor(offsets, indices, values, size=(size, size), check_invariants=True)
            plans = {}
            for name, long_only in (("triton-segment", False), ("triton-hybrid", True)):
                begin = perf_counter()
                plan = make_segment_plan(cpu_offsets, 64, long_rows_only=long_only).cuda()
                torch.cuda.synchronize()
                plans[name] = (plan, (perf_counter() - begin) * 1e6)
            for width in ((64,) if args.profile_method else (64, 128)):
                dense = torch.randn((size, width), device="cuda")
                methods = {
                    "torch-csr": lambda: torch.sparse.mm(csr, dense),
                    "triton-row": lambda: csr_spmm(offsets, indices, values, dense),
                }
                methods.update({
                    name: lambda plan=plan: csr_spmm(offsets, indices, values, dense,
                                                     segments=plan, segment_size=64)
                    for name, (plan, _) in plans.items()
                })
                if args.sweep_row_tiles or args.profile_method in ROW_TILES:
                    methods.update({
                        name: lambda k=k, warps=warps: csr_spmm(
                            offsets, indices, values, dense, block_k=k, num_warps=warps)
                        for name, (k, warps) in ROW_TILES.items()
                    })
                ref = methods["torch-csr"]()
                for callback in methods.values():
                    torch.testing.assert_close(callback(), ref, rtol=0.0002, atol=0.0002)
                if args.profile_method:
                    torch.cuda.synchronize()
                    torch.cuda.profiler.start()
                    try:
                        with torch.cuda.nvtx.range(f"spmm/{args.profile_method}"):
                            for _ in range(32):
                                methods[args.profile_method]()
                            torch.cuda.synchronize()
                    finally:
                        torch.cuda.profiler.stop()
                    return
                graphs = {name: capture(callback) for name, callback in methods.items()}
                names = tuple(methods)
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(len(names) if args.sweep_row_tiles else 5):
                        i = (repeat + args.phase) % len(names)
                        for name in names[i:] + names[:i]:
                            call = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            us = sample(call, clock, 12, start, end)
                            plan, prep = plans.get(name, (None, 0))
                            plan_stats = (plan.numel() * plan.element_size(), prep) if plan is not None else (0, 0)
                            writer.writerow((pattern, width, values.numel(), name, clock, repeat + 1, round(us, 4), *plan_stats))
                f.flush()
                print(pattern, width, "passed", flush=True)


if __name__ == "__main__":
    main()
