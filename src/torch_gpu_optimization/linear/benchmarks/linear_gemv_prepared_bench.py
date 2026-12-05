"""Compare dynamic and prepared launch overhead for single-row GEMV."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_gemv_split import linear_gemv_split, prepare_gemv_split
from torch_gpu_optimization.linear.benchmarks.linear_splitk_bench import inputs

CASES = ((67, 131077), (193, 65543), (4096, 4096), (4033, 4097))
METHODS = ("torch-linear", "torch-out", "simt-dynamic", "simt-out", "simt-prepared")


def check_edges():
    for dtype in (torch.float16, torch.bfloat16):
        for splits in (1, 16):
            a, weight = inputs((1, 3, 259), dtype)
            out = a.new_empty((1, 3))
            run = prepare_gemv_split(a, weight, out=out, splits=splits)
            assert run() is out
            graph = capture(run)
            a.mul_(0.5)
            weight.add_(0.125)
            out.fill_(float("nan"))
            graph.replay()
            expected = (a.double() @ weight.double().T).to(dtype)
            torch.testing.assert_close(out, expected, atol=0.008, rtol=0.008)
            torch.testing.assert_close(out, linear_gemv_split(a, weight, splits=splits), atol=0, rtol=0)
            zero = prepare_gemv_split(a[:, :0].contiguous(), weight[:, :0].contiguous(), out=out)
            assert zero() is out
            torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)
            assert prepare_gemv_split(a, weight[:0])().shape == (1, 0)
    print("Prepared GEMV buffer reuse, input changes, zero dimensions and Graph replay passed", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=METHODS)
    parser.add_argument("--profile-case", type=int, choices=range(len(CASES)), default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(9311 + args.phase)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    check_edges()
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               phase=args.phase, profile=args.profile, profile_case=args.profile_case if args.profile else None,
               commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with ((args.out / "latency.csv").open("w", newline="") as file,
          (args.out / "memory.csv").open("w", newline="") as memory_file):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("n", "k", "dtype", "clock", "method", "repeat", "us"))
        memory = csv.writer(memory_file, lineterminator="\n")
        memory.writerow(("n", "k", "dtype", "method", "incremental_peak", "resident_workspace", "prepare_us", "max_abs"))
        for dtype in ((torch.float16,) if args.profile else (torch.float16, torch.bfloat16)):
            for n, k in ((CASES[args.profile_case],) if args.profile else CASES):
                a, w = inputs((1, n, k), dtype)
                transposed = w.T
                w4_long = k >= 65536
                config = dict(splits=16 if w4_long else 1, rows_per_cta=2 if w4_long else 4,
                              block_k=512, num_warps=4)
                torch_out, simt_out, bound_out = (a.new_empty((1, n)) for _ in range(3))
                started = perf_counter()
                prepared = prepare_gemv_split(a, w, out=bound_out, **config)
                prepare_us = (perf_counter() - started) * 1e6
                methods = {
                    "torch-linear": lambda: torch.nn.functional.linear(a, w),
                    "torch-out": lambda: torch.mm(a, transposed, out=torch_out),
                    "simt-dynamic": lambda: linear_gemv_split(a, w, **config),
                    "simt-out": lambda: linear_gemv_split(a, w, out=simt_out, **config),
                    "simt-prepared": prepared,
                }
                expected = (a.double() @ w.double().T).to(dtype)
                tol = 0.002 if dtype == torch.float16 else 0.008
                for name, run in methods.items():
                    actual = run()
                    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
                    error = (actual.float() - expected.float()).abs().max().item()
                    del actual
                    torch.cuda.synchronize()
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    actual = run()
                    torch.cuda.synchronize()
                    peak = torch.cuda.max_memory_allocated() - before
                    memory.writerow((n, k, str(dtype), name, peak,
                                     16 * n * 4 if name == "simt-prepared" and w4_long else 0,
                                     prepare_us if name == "simt-prepared" else 0, error))
                    del actual
                if args.profile:
                    torch.cuda.synchronize()
                    torch.cuda.profiler.start()
                    try:
                        for _ in range(32):
                            methods[args.profile]()
                        torch.cuda.synchronize()
                    finally:
                        torch.cuda.profiler.stop()
                    return
                graphs = {name: capture(run) for name, run in methods.items()}
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(15):
                        pivot = (args.phase + repeat) % len(METHODS)
                        for name in METHODS[pivot:] + METHODS[:pivot]:
                            run = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            writer.writerow((n, k, str(dtype), clock, name, repeat + 1,
                                             round(sample(run, clock, 12, start, end), 4)))
                file.flush()
                memory_file.flush()
                print(n, k, dtype, "passed", flush=True)


if __name__ == "__main__":
    main()
