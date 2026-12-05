"""Compare sampled dot execution on block-local, mixed and irregular CSR masks."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import sampled_dot
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid


def make_mask(n, pattern, seed):
    rng = torch.Generator().manual_seed(seed)
    offsets, columns = [0], []
    for row in range(n):
        if pattern == "irregular":
            cols = torch.randperm(n, generator=rng)[:16].sort().values
        else:
            start = row // 16 * 16
            local = torch.arange(start, min(start + 16, n))
            if pattern == "mixed" and n > 16:
                extra = torch.randperm(n, generator=rng)[:8]
                local = torch.cat((local, extra)).unique(sorted=True)
            cols = local
        columns.append(cols.int())
        offsets.append(offsets[-1] + cols.numel())
    return torch.tensor(offsets, dtype=torch.int32), torch.cat(columns)


def check_edges():
    offsets, cols = make_mask(35, "mixed", 11)
    a, b = (torch.randn((35, 73), device="cuda", dtype=torch.bfloat16) for _ in range(2))
    rows = torch.arange(35).repeat_interleave(offsets.diff()).cuda()
    plan = make_hybrid_plan(offsets, cols, (35, 35), minimum=64).to("cuda")
    call = lambda: sampled_dot_hybrid(a, b, plan)
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = call()
    a.mul_(0.5)
    b.add_(0.25)
    graph.replay()
    ref = (a[rows].double() * b[cols.cuda()].double()).sum(1).float()
    torch.testing.assert_close(result, ref, atol=2e-5, rtol=2e-5)
    empty = make_hybrid_plan(torch.zeros(36, dtype=torch.int32), cols[:0], (35, 35)).to("cuda")
    assert sampled_dot_hybrid(a, b, empty).numel() == 0
    shifted = cols + 1
    plan = make_hybrid_plan(offsets, shifted, (35, 41), minimum=64).to("cuda")
    left = a.half()
    right = torch.randn((41, 73), device="cuda", dtype=torch.float16)
    ref = (left[rows].double() * right[shifted.cuda()].double()).sum(1).float()
    torch.testing.assert_close(sampled_dot_hybrid(left, right, plan), ref, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(sampled_dot(left, right, rows.int(), shifted.cuda()), ref, atol=2e-5, rtol=2e-5)
    irregular = make_hybrid_plan(offsets, shifted, (35, 41), minimum=256).to("cuda")
    assert irregular.blocks.numel() == irregular.destinations.numel() == 0
    torch.testing.assert_close(sampled_dot_hybrid(left, right, irregular), ref, atol=2e-5, rtol=2e-5)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=("hybrid", "triton-edge-bf16", "triton-edge-fp32", "torch-csr"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(150 + args.phase)
    torch.backends.cuda.matmul.allow_tf32 = False
    check_edges()
    meta = dict(phase=args.phase, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                triton=triton.__version__, tf32=False, threshold=128,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).resolve().parent, text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("pattern", "width", "nnz", "tiles", "tail_nnz", "method", "clock",
                         "repeat", "us", "peak_bytes", "plan_bytes", "prepare_us"))
        for pattern in (("mixed",) if args.profile else ("block", "mixed", "irregular")):
            n = 4096
            offsets, cols = make_mask(n, pattern, 240 + args.phase)
            rows = torch.arange(n, dtype=torch.int32).repeat_interleave(offsets.diff()).cuda()
            cols_gpu = cols.cuda()
            mask = torch.sparse_csr_tensor(offsets.cuda(), cols_gpu, torch.zeros(cols.numel(), device="cuda"),
                                           size=(n, n), check_invariants=True)
            torch.cuda.synchronize()
            begin = perf_counter()
            plan = make_hybrid_plan(offsets, cols, (n, n)).to("cuda")
            torch.cuda.synchronize()
            prep = (perf_counter() - begin) * 1e6
            for width in ((128,) if args.profile else (64, 128)):
                a, b = (torch.randn((n, width), device="cuda", dtype=torch.bfloat16) for _ in range(2))
                af, bf = a.float(), b.float()
                methods = {
                    "hybrid": lambda: sampled_dot_hybrid(a, b, plan),
                    "triton-edge-bf16": lambda: sampled_dot(a, b, rows, cols_gpu),
                    "triton-edge-fp32": lambda: sampled_dot(af, bf, rows, cols_gpu),
                    "torch-csr": lambda: torch.sparse.sampled_addmm(mask, af, bf.T, beta=0).values(),
                }
                ref = (af[rows].double() * bf[cols_gpu].double()).sum(1).float()
                peaks = {}
                for name, call in methods.items():
                    torch.testing.assert_close(call(), ref, atol=2e-5, rtol=2e-5)
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    output = call()
                    torch.cuda.synchronize()
                    peaks[name] = torch.cuda.max_memory_allocated() - before
                    del output
                if args.profile:
                    torch.cuda.profiler.start()
                    try:
                        for _ in range(32):
                            methods[args.profile]()
                        torch.cuda.synchronize()
                    finally:
                        torch.cuda.profiler.stop()
                    return
                graphs = {name: capture(call) for name, call in methods.items()}
                names = tuple(methods)
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(8):
                        i = (repeat + args.phase) % len(names)
                        for name in names[i:] + names[:i]:
                            call = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            size = plan.nbytes if name == "hybrid" else rows.numel()*4 if name.startswith("triton-edge") else 0
                            writer.writerow((pattern, width, cols.numel(), plan.blocks.shape[0], plan.tail_rows.numel(),
                                             name, clock, repeat + 1, round(sample(call, clock, 12, start, end), 4),
                                             peaks[name], size, prep if name == "hybrid" else 0))
                f.flush()
                print(pattern, width, "passed", flush=True)


if __name__ == "__main__":
    main()
