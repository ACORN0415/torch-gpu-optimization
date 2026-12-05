"""Compare CSR sampled dot latency and temporary allocation on shared inputs."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.sparse.spmm.sparse_spmm import make_segment_plan
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_bench import matrix
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import sampled_dot, sampled_dot_csr


def edge_rows(offsets, device):
    counts = offsets.diff()
    return torch.arange(counts.numel(), dtype=torch.int32).repeat_interleave(counts).to(device)


def check_edges():
    a = torch.randn((3, 73), device="cuda")
    b = torch.randn((4, 73), device="cuda")
    offsets = torch.tensor([0, 1, 1, 3], dtype=torch.int32)
    cols = torch.tensor([2, 0, 3], dtype=torch.int32, device="cuda")
    rows = edge_rows(offsets, a.device)

    def call():
        return sampled_dot(a, b, rows, cols)

    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = call()
    a.add_(0.25)
    b.mul_(0.5)
    rows.copy_(rows.roll(1))
    cols.copy_(cols.roll(-1))
    graph.replay()
    torch.testing.assert_close(output, (a[rows] * b[cols]).sum(1), atol=2e-5, rtol=2e-5)
    assert sampled_dot(a, b, rows[:0], cols[:0]).numel() == 0
    offsets_gpu = offsets.cuda()
    for width in (1, 73, 1024):
        x = torch.randn((3, width), device=a.device)
        y = torch.randn((4, width), device=b.device)
        ref = (x[rows].double() * y[cols].double()).sum(1).float()
        torch.testing.assert_close(sampled_dot(x, y, rows, cols), ref, atol=2e-5, rtol=2e-5)

    def csr_call():
        return sampled_dot_csr(a, b, offsets_gpu, cols)

    csr_call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = csr_call()
    offsets_gpu.copy_(torch.tensor([0, 0, 2, 3], dtype=torch.int32, device="cuda"))
    graph.replay()
    new_rows = torch.tensor([1, 1, 2], dtype=torch.int32, device="cuda")
    torch.testing.assert_close(output, (a[new_rows] * b[cols]).sum(1), atol=2e-5, rtol=2e-5)
    plan = make_segment_plan(torch.tensor([0, 0, 2, 3], dtype=torch.int32), 16).cuda()
    torch.testing.assert_close(sampled_dot_csr(a, b, offsets_gpu, cols, plan=plan), output)
    assert sampled_dot_csr(a, b, torch.zeros_like(offsets_gpu), cols[:0]).numel() == 0
    counts = torch.tensor([0, 15, 16, 17, 65], dtype=torch.int32)
    boundaries = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    boundary_offsets = boundaries.cuda()
    boundary_cols = torch.cat([torch.arange(n, dtype=torch.int32) for n in counts.tolist()]).cuda()
    boundary_rows = edge_rows(boundaries, a.device)
    plans = [None, make_segment_plan(boundaries, 16).cuda(),
             make_segment_plan(boundaries, 16, long_rows_only=True).cuda()]
    for width in (1, 73, 1024):
        x = torch.randn((counts.numel(), width), device=a.device)
        y = torch.randn((65, width), device=a.device)
        ref = (x[boundary_rows].double() * y[boundary_cols].double()).sum(1).float()
        for plan in plans:
            actual = sampled_dot_csr(x, y, boundary_offsets, boundary_cols, plan=plan)
            torch.testing.assert_close(actual, ref, atol=2e-5, rtol=2e-5)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile-method", choices=("torch-csr", "torch-gather", "triton-edge", "triton-csr", "triton-tiled"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(751 + args.phase)
    torch.backends.cuda.matmul.allow_tf32 = False
    check_edges()
    info = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                phase=args.phase, tf32=False, matrix_size=4096,
                source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).resolve().parent, text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("pattern", "features", "nnz", "method", "clock", "repeat", "us",
                         "peak_allocated_delta_bytes", "metadata_bytes", "prepare_us"))
        for pattern in (("skewed",) if args.profile_method else ("uniform", "skewed")):
            offsets, cols, values = matrix(4096, 4096, pattern, 102 + args.phase)
            offsets_gpu = offsets.cuda()
            mask = torch.sparse_csr_tensor(offsets_gpu, cols, values, size=(4096, 4096),
                                           check_invariants=True)
            torch.cuda.synchronize()
            begin = perf_counter()
            rows = edge_rows(offsets, cols.device)
            torch.cuda.synchronize()
            prep = (perf_counter() - begin) * 1e6
            begin = perf_counter()
            plan = make_segment_plan(offsets, 16).cuda()
            torch.cuda.synchronize()
            plan_prep = (perf_counter() - begin) * 1e6
            for width in ((128,) if args.profile_method else (64, 128)):
                a, b = (torch.randn((4096, width), device="cuda") for _ in range(2))
                methods = {
                    "torch-csr": lambda: torch.sparse.sampled_addmm(mask, a, b.T, beta=0).values(),
                    "torch-gather": lambda: (a[rows] * b[cols]).sum(1),
                    "triton-edge": lambda: sampled_dot(a, b, rows, cols),
                    "triton-csr": lambda: sampled_dot_csr(a, b, offsets_gpu, cols),
                    "triton-tiled": lambda: sampled_dot_csr(a, b, offsets_gpu, cols, plan=plan),
                }
                reference = (a[rows].double() * b[cols].double()).sum(1).float()
                peaks = {}
                for name, call in methods.items():
                    torch.testing.assert_close(call(), reference, atol=2e-5, rtol=2e-5)
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    output = call()
                    torch.cuda.synchronize()
                    peaks[name] = torch.cuda.max_memory_allocated() - before
                    del output
                if args.profile_method:
                    torch.cuda.profiler.start()
                    try:
                        with torch.cuda.nvtx.range(f"sddmm/{args.profile_method}"):
                            for _ in range(32):
                                methods[args.profile_method]()
                            torch.cuda.synchronize()
                    finally:
                        torch.cuda.profiler.stop()
                    return
                graphs = {name: capture(call) for name, call in methods.items()}
                names = tuple(methods)
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(5):
                        i = (repeat + args.phase) % len(names)
                        for name in names[i:] + names[:i]:
                            call = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            us = sample(call, clock, 12, start, end)
                            metadata = {
                                "torch-gather": (rows.numel() * rows.element_size(), prep),
                                "triton-edge": (rows.numel() * rows.element_size(), prep),
                                "triton-tiled": (plan.numel() * plan.element_size(), plan_prep),
                            }.get(name, (0, 0))
                            writer.writerow((pattern, width, cols.numel(), name, clock, repeat + 1,
                                             round(us, 4), peaks[name], *metadata))
                f.flush()
                print(pattern, width, "passed", flush=True)


if __name__ == "__main__":
    main()
