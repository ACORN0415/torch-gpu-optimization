"""Measure fused SmoothQuant channel rescaling on held-out synthetic inputs."""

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
from torch_gpu_optimization.linear.benchmarks.linear_int8_bench import SHAPES
from torch_gpu_optimization.linear.benchmarks.linear_int8_dynamic_bench import TILES, torch_quantize


def check_quantizer():
    for width in (73, 65536):
        x = torch.randn((3, width), device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        inverse = torch.rand(width, device="cuda") + 0.5
        actual = quantize_rows_int8(x, inverse_channel_scale=inverse)
        expected = torch_quantize(x.float() * inverse)
        for got, want in zip(actual, expected):
            torch.testing.assert_close(got, want, atol=0, rtol=0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=("bf16", "int8", "smooth-int8", "smooth-materialized"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(1605 + args.phase)
    check_quantizer()
    info = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                phase=args.phase, alpha=0.5, calibration_rows=128, outlier_scale=32,
                source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).resolve().parent, text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f, (args.out / "error.csv").open("w", newline="") as e:
        writer, errors = csv.writer(f, lineterminator="\n"), csv.writer(e, lineterminator="\n")
        writer.writerow(("m", "n", "k", "method", "clock", "repeat", "us", "peak_allocated_delta_bytes"))
        errors.writerow(("m", "n", "k", "distribution", "method", "relative_l2_bf16", "max_abs_bf16"))
        cases = list(zip(SHAPES, TILES))
        for (m, n, k), tile in (cases[-1:] if args.profile else cases):
            w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / math.sqrt(k)
            bias32 = torch.zeros(n, device="cuda")
            qw, sw = torch_quantize(w)
            calibration = torch.randn((128, k), device="cuda", dtype=torch.bfloat16)
            calibration[:, :4] *= 32
            w32 = w.float()
            a_peak = calibration.float().abs().amax(0).clamp_min(1e-5)
            w_peak = w32.abs().amax(0).clamp_min(1e-5)
            channel = a_peak.sqrt() / w_peak.sqrt()
            inverse = channel.reciprocal()
            sqw, ssw = torch_quantize(w32 * channel)
            del calibration, w32, a_peak, w_peak, channel

            def bf16(x):
                return torch.nn.functional.linear(x, w)

            def int8(x):
                q, sx = quantize_rows_int8(x)
                return linear_int8(q, qw, sx, sw, bias32, tile=tile)

            def smooth(x):
                q, sx = quantize_rows_int8(x, inverse_channel_scale=inverse)
                return linear_int8(q, sqw, sx, ssw, bias32, tile=tile)

            def materialized(x):
                q, sx = quantize_rows_int8(x.float() * inverse)
                return linear_int8(q, sqw, sx, ssw, bias32, tile=tile)

            normal = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            fixed, shifted = normal.clone(), normal.clone()
            fixed[:, :4] *= 32
            shifted[:, 4:8] *= 32
            for distribution, x in (("normal", normal), ("fixed", fixed), ("shifted", shifted)):
                actual = quantize_rows_int8(x, inverse_channel_scale=inverse)
                expected = torch_quantize(x.float() * inverse)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, atol=0, rtol=0)
                torch.testing.assert_close(smooth(x), materialized(x), atol=0, rtol=0)
                ref = bf16(x).float()
                norm = ref.norm()
                for name, fn in (("int8", int8), ("smooth-int8", smooth)):
                    result = fn(x).float()
                    delta = result - ref
                    errors.writerow((m, n, k, distribution, name, (delta.norm() / norm).item(),
                                     delta.abs().max().item()))
            methods = {"bf16": lambda: bf16(fixed), "int8": lambda: int8(fixed),
                       "smooth-int8": lambda: smooth(fixed),
                       "smooth-materialized": lambda: materialized(fixed)}
            if args.profile:
                methods[args.profile]()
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
                        writer.writerow((m, n, k, name, clock, repeat + 1,
                                         round(sample(call, clock, 12, start, end), 4), peaks[name]))
            f.flush()
            print(m, n, k, "passed", flush=True)


if __name__ == "__main__":
    main()
