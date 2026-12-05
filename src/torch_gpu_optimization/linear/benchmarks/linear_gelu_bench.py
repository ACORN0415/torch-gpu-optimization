"""Compare fused Linear + GELU with PyTorch eager and torch.compile."""

import argparse
from collections import Counter
import csv
import json
from functools import partial
from pathlib import Path
import subprocess

import torch
from torch.nn import functional as F

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_gelu import linear_gelu


def eager(a, weight, bias, approximate="none"):
    return F.gelu(F.linear(a, weight, bias), approximate=approximate)


def inputs(m, k, n, dtype):
    a = torch.randn(m, k, device="cuda", dtype=dtype)
    weight = torch.randn(n, k, device="cuda", dtype=dtype) * max(k, 1)**-0.5
    bias = torch.randn(n, device="cuda", dtype=dtype) * 0.1
    return a, weight, bias


def check():
    for dtype in (torch.float16, torch.bfloat16):
        for shape in ((0, 65, 73), (2, 0, 73), (1, 65, 73), (3, 65, 73), (17, 129, 97)):
            args = inputs(*shape, dtype)
            for approximate in ("none", "tanh"):
                torch.testing.assert_close(linear_gelu(*args, approximate=approximate),
                                           eager(*args, approximate=approximate), rtol=0.012, atol=0.012)
                if shape[0] == 1:
                    torch.testing.assert_close(linear_gelu(*args, approximate=approximate, gemv=True),
                                               eager(*args, approximate=approximate), rtol=0.012, atol=0.012)
    print("FP16/BF16, odd and empty dimensions, and both GELU variants passed.", flush=True)


def audit(method):
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = method()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - resident
    output_bytes = out.numel() * out.element_size()
    del out
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profile:
        method()
        torch.cuda.synchronize()
    kernels = Counter(event.name for event in profile.events()
                      if event.device_type == torch.autograd.DeviceType.CUDA)
    return dict(peak_extra_bytes=peak, output_bytes=output_bytes, gpu_events=dict(kernels))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--approximate", choices=("none", "tanh"), default="none")
    parser.add_argument("--compile-mode", choices=("default", "max-autotune-no-cudagraphs"), default="default")
    parser.add_argument("--static-compile", action="store_true")
    parser.add_argument("--audit", action="store_true", help="Record peaks and GPU events after timing.")
    parser.add_argument("--batches", type=int, nargs="+", default=(1, 8, 32, 128))
    parser.add_argument("--widths", type=int, nargs="+", default=(512, 1024, 4096))
    args = parser.parse_args()
    if min(args.repeats, *args.batches, *args.widths) < 1:
        parser.error("timing repeats and dimensions must be positive")

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(730 + args.phase)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    check()
    dtype = getattr(torch, args.dtype)
    if args.static_compile:
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit,
                                                   len(args.widths) * len(args.batches) + 1)
    compiled = torch.compile(eager, fullgraph=True, dynamic=not args.static_compile, mode=args.compile_mode)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                                     text=True).strip()
    audit_rows = []
    with (args.out / "latency.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("source_commit", "dtype", "approximate", "compile_mode", "static_compile", "m", "k", "n",
                         "clock", "repeat", "method", "microseconds", "max_abs_error"))
        for k in args.widths:
            for m in args.batches:
                n = 4 * k if k < 4096 else k
                tensors = inputs(m, k, n, dtype)
                opts = dict(approximate=args.approximate)
                methods = {
                    "eager": partial(eager, *tensors, **opts),
                    "compile": partial(compiled, *tensors, **opts),
                    "triton-32x32": partial(linear_gelu, *tensors, **opts, tile_n=32, tile_k=32),
                    "triton-64x32": partial(linear_gelu, *tensors, **opts, tile_n=64, tile_k=32),
                    "triton-128x64": partial(linear_gelu, *tensors, **opts, tile_n=128, tile_k=64),
                }
                if m == 1 and k <= 4096:
                    methods["triton-gemv"] = partial(linear_gelu, *tensors, **opts, gemv=True)
                expected = methods["eager"]()
                errors = {}
                for name, method in methods.items():
                    actual = method()
                    torch.testing.assert_close(actual, expected, rtol=0.012, atol=0.012)
                    errors[name] = (actual.float() - expected.float()).abs().max().item()
                graphs = {name: capture(method) for name, method in methods.items()}
                names = tuple(methods)
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(args.repeats):
                        shift = (repeat + args.phase) % len(names)
                        for name in names[shift:] + names[:shift]:
                            fn = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            us = sample(fn, clock, 20, start, end)
                            writer.writerow((source, args.dtype, args.approximate, args.compile_mode, args.static_compile, m, k, n,
                                             clock, repeat + 1, name, round(us, 4), errors[name]))
                file.flush()
                if args.audit:
                    for name, method in methods.items():
                        audit_rows.append(dict(m=m, k=k, n=n, method=name, **audit(method)))
                print(args.dtype, m, k, n, "complete", flush=True)
    if args.audit:
        (args.out / "audit.json").write_text(json.dumps(audit_rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
