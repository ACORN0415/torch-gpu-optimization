"""Benchmark the INT8 epilogue against same-precision PyTorch and BF16 linear."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_int8 import linear_int8


TILES = ((16, 64, 64), (32, 64, 64), (32, 128, 64), (64, 64, 64), (64, 128, 64))
SHAPES = ((1, 4608, 4608), (16, 4608, 4608), (128, 4608, 4608), (512, 13824, 4608))


def int_mm(a, w):
    m, k = a.shape
    n = w.shape[0]
    pad_rows = max(32, triton.cdiv(m, 8) * 8) - m
    left = torch.nn.functional.pad(a, (0, -k % 8, 0, pad_rows)) if pad_rows or k % 8 else a
    right = torch.nn.functional.pad(w, (0, -k % 8, 0, -n % 8)) if n % 8 or k % 8 else w
    return torch._int_mm(left, right.T)[:m, :n]


def problem(m, n, k):
    a, w = (torch.randint(-128, 128, shape, device="cuda", dtype=torch.int8)
            for shape in ((m, k), (n, k)))
    sa, sw = (torch.rand(size, device="cuda") / 128 for size in (m, n))
    bias = torch.randn(n, device="cuda")
    return a, w, sa, sw, bias


def compare(args):
    a, w, sa, sw, bias = args
    accum = int_mm(a, w)
    ref = ((accum.float() * sa[:, None]) * sw[None, :] + bias).bfloat16()
    for tile in TILES:
        torch.testing.assert_close(linear_int8(*args, tile=tile, integer_output=True), accum, atol=0, rtol=0)
        torch.testing.assert_close(linear_int8(*args, tile=tile), ref, atol=0, rtol=0)


def check_graph():
    a, w, sa, sw, bias = problem(3, 79, 73)
    inputs = a, w, sa, sw, bias
    linear_int8(*inputs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = linear_int8(*inputs)
    a.copy_(a.roll(1, dims=0))
    sa.mul_(0.5)
    bias.add_(0.25)
    graph.replay()
    expected = (int_mm(a, w).float() * sa[:, None] * sw[None, :] + bias).bfloat16()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile-method", choices=("torch-int8", "torch-bf16", "triton"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(923 + args.phase)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    compare(problem(3, 79, 73))
    check_graph()
    torch.cuda.synchronize()
    info = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                phase=args.phase, reduced_precision_bf16=False, tiles=TILES,
                source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).resolve().parent, text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("m", "n", "k", "method", "tile", "clock", "repeat", "us", "peak_allocated_delta_bytes"))
        for m, n, k in (SHAPES[-1:] if args.profile_method else SHAPES):
            inputs = problem(m, n, k)
            a, w, sa, sw, bias = inputs
            compare(inputs)
            a16 = (a.float() * sa[:, None]).bfloat16()
            w16 = (w.float() * sw[:, None]).bfloat16()
            b16 = bias.bfloat16()
            methods = {
                ("torch-int8", None): lambda: (int_mm(a, w).float() * sa[:, None] * sw[None, :] + bias).bfloat16(),
                ("torch-bf16", None): lambda: torch.nn.functional.linear(a16, w16, b16),
            }
            methods.update({("triton", tile): lambda tile=tile: linear_int8(*inputs, tile=tile) for tile in TILES})
            if args.profile_method:
                key = (args.profile_method, (64, 128, 64) if args.profile_method == "triton" else None)
                call = methods[key]
                call()
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
                try:
                    with torch.cuda.nvtx.range(f"int8-linear/{args.profile_method}"):
                        for _ in range(32):
                            call()
                        torch.cuda.synchronize()
                finally:
                    torch.cuda.profiler.stop()
                return
            peaks = {}
            for key, call in methods.items():
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                out = call()
                torch.cuda.synchronize()
                peaks[key] = torch.cuda.max_memory_allocated() - before
                del out
            graphs = {key: capture(call) for key, call in methods.items()}
            names = tuple(methods)
            for clock in ("graph-gpu", "eager-wall"):
                for repeat in range(5):
                    i = (repeat + args.phase) % len(names)
                    for key in names[i:] + names[:i]:
                        call = graphs[key].replay if clock == "graph-gpu" else methods[key]
                        us = sample(call, clock, 12, start, end)
                        name, tile = key
                        writer.writerow((m, n, k, name, str(tile or ""), clock, repeat + 1, round(us, 4), peaks[key]))
            f.flush()
            print(m, n, k, "passed", flush=True)


if __name__ == "__main__":
    main()
