"""Time online activation quantization, dense linear and the BF16 control."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_int8 import linear_int8, quantize_rows_int8
from torch_gpu_optimization.linear.benchmarks.linear_int8_bench import SHAPES, int_mm


TILES = ((16, 64, 64), (16, 64, 64), (64, 64, 64), (64, 128, 64))


def torch_quantize(x):
    values = x.float()
    peak = values.abs().amax(dim=1)
    scale = torch.where(peak == 0, 1.0, (peak * (1.0 / 127.0)).clamp_min(torch.finfo(torch.float32).tiny))
    return (values / scale[:, None]).round().clamp(-127, 127).to(torch.int8), scale


def check_quantizer():
    x = torch.tensor([[127, 0.5, 1.5, -0.5, -2.5], [0, 0, 0, 0, 0]],
                     dtype=torch.bfloat16, device="cuda")
    x[1, 1] = torch.finfo(torch.bfloat16).tiny
    q, s = quantize_rows_int8(x)
    ref, scales = torch_quantize(x)
    torch.testing.assert_close(q, ref, atol=0, rtol=0)
    torch.testing.assert_close(s, scales, atol=0, rtol=0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, s = quantize_rows_int8(x)
    x[1].zero_()
    x[0].neg_()
    graph.replay()
    ref, scales = torch_quantize(x)
    torch.testing.assert_close(q, ref, atol=0, rtol=0)
    torch.testing.assert_close(s, scales, atol=0, rtol=0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=("torch-int8", "triton-int8", "bf16"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(800 + args.phase)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    check_quantizer()
    info = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                phase=args.phase, source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).resolve().parent, text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f, (args.out / "error.csv").open("w", newline="") as e:
        writer, errors = csv.writer(f, lineterminator="\n"), csv.writer(e, lineterminator="\n")
        writer.writerow(("m", "n", "k", "method", "clock", "repeat", "us", "peak_allocated_delta_bytes"))
        errors.writerow(("m", "n", "k", "input", "relative_l2_bf16", "max_abs_bf16", "max_abs_same_int8"))
        cases = list(zip(SHAPES, TILES))
        for (m, n, k), tile in (cases[-1:] if args.profile else cases):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / math.sqrt(k)
            qw, sw = torch_quantize(w)
            bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)
            bias32 = bias.float()

            def eager_int8(x):
                q, scale = torch_quantize(x)
                return (int_mm(q, qw).float() * scale[:, None] * sw[None, :] + bias32).bfloat16()

            def fused_int8(x):
                q, scale = quantize_rows_int8(x)
                return linear_int8(q, qw, scale, sw, bias32, tile=tile)

            def bf16(x):
                return torch.nn.functional.linear(x, w, bias)

            for regime, inputs in (("gaussian", x), ("outlier", x.clone())):
                if regime == "outlier":
                    inputs[:, 0] *= 32
                for candidate, expected in zip(quantize_rows_int8(inputs), torch_quantize(inputs)):
                    torch.testing.assert_close(candidate, expected, atol=0, rtol=0)
                actual, same, original = fused_int8(inputs), eager_int8(inputs), bf16(inputs)
                same_error = (actual.float() - same.float()).abs().max().item()
                torch.testing.assert_close(actual, same, atol=0, rtol=0)
                delta = actual.float() - original.float()
                errors.writerow((m, n, k, regime, (delta.norm() / original.float().norm()).item(),
                                 delta.abs().max().item(), same_error))
                del actual, same, original, delta
            methods = {"torch-int8": lambda: eager_int8(x),
                       "triton-int8": lambda: fused_int8(x),
                       "bf16": lambda: bf16(x),
                       "torch-quantize": lambda: torch_quantize(x),
                       "triton-quantize": lambda: quantize_rows_int8(x)}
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
            peaks = {}
            for name, method in methods.items():
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                result = method()
                torch.cuda.synchronize()
                peaks[name] = torch.cuda.max_memory_allocated() - before
                del result
            graphs = {name: capture(method) for name, method in methods.items()}
            names = tuple(methods)
            for clock in ("graph-gpu", "eager-wall"):
                for repeat in range(5):
                    i = (repeat + args.phase) % len(names)
                    for name in names[i:] + names[:i]:
                        call = graphs[name].replay if clock == "graph-gpu" else methods[name]
                        us = sample(call, clock, 12, start, end)
                        writer.writerow((m, n, k, name, clock, repeat + 1, round(us, 4), peaks[name]))
            f.flush()
            print(m, n, k, "passed", flush=True)


if __name__ == "__main__":
    main()
