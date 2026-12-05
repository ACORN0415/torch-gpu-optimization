"""Measure group-wise INT8 at the same BF16 output contract."""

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
from torch_gpu_optimization.linear.linear_int8_block import block_linear
from torch_gpu_optimization.linear.benchmarks.linear_int8_dynamic_bench import TILES, torch_quantize


def quantize_groups(x, group):
    q, scales = quantize_rows_int8(x.view(-1, group))
    return q.view_as(x), scales.view(x.shape[0], -1)


def check_group_linear():
    for group in (64, 128, 256):
        a = torch.randn((3, group * 2), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((79, group * 2), device="cuda", dtype=torch.bfloat16)
        qa, sa = quantize_groups(a, group)
        qw, sw = quantize_groups(w, group)
        ref = 0
        for i, at in enumerate(range(0, a.shape[1], group)):
            x = qa[:, at:at + group].contiguous()
            y = qw[:, at:at + group].contiguous()
            ref = ref + int_mm(x, y).float() * sa[:, i, None] * sw[None, :, i]
        torch.testing.assert_close(block_linear(qa, qw, sa, sw, group=group),
                                   ref.bfloat16(), atol=0, rtol=0)
        rw, rs = torch_quantize(w)
        row_ref = 0
        for i, at in enumerate(range(0, a.shape[1], group)):
            x = qa[:, at:at + group].contiguous()
            y = rw[:, at:at + group].contiguous()
            row_ref = row_ref + int_mm(x, y).float() * sa[:, i, None]
        torch.testing.assert_close(block_linear(qa, rw, sa, rs, group=group, rowwise_weights=True),
                                   (row_ref * rs).bfloat16(), atol=0, rtol=0)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=("int8", "group-128", "group-128-packed", "activation-group-128", "activation-group-128-loop"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1844 + args.phase)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    check_group_linear()
    info = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                phase=args.phase,
                source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                    cwd=Path(__file__).resolve().parent, text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f, (args.out / "error.csv").open("w", newline="") as e:
        writer, errors = csv.writer(f, lineterminator="\n"), csv.writer(e, lineterminator="\n")
        writer.writerow(("m", "n", "k", "method", "clock", "repeat", "us", "peak_allocated_delta_bytes"))
        errors.writerow(("m", "n", "k", "distribution", "method", "relative_l2_bf16"))
        cases = list(zip(SHAPES, TILES))
        for (m, n, k), tile in (cases[-1:] if args.profile else cases):
            w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16) / math.sqrt(k)
            bias = torch.zeros(n, device="cuda")
            qw, sw = torch_quantize(w)
            weights = {g: quantize_groups(w, g) for g in (64, 128, 256)}
            packed_scales = weights[128][1].T.contiguous()
            repeated_scales = sw.repeat(k // 128, 1)

            def int8(x):
                q, s = quantize_rows_int8(x)
                return linear_int8(q, qw, s, sw, bias, tile=tile)

            def grouped(x, group):
                q, s = quantize_groups(x, group)
                gw, gs = weights[group]
                return block_linear(q, gw, s, gs, group=group, tile=tile[:2])

            def packed(x):
                q, s = quantize_groups(x, 128)
                return block_linear(q, weights[128][0], s, packed_scales, group=128,
                                    tile=tile[:2], transposed_scales=True)

            def activation_group(x):
                q, s = quantize_groups(x, 128)
                return block_linear(q, qw, s, sw, group=128, tile=tile[:2], rowwise_weights=True)

            def activation_group_loop(x):
                q, s = quantize_groups(x, 128)
                return block_linear(q, qw, s, repeated_scales, group=128,
                                    tile=tile[:2], transposed_scales=True)

            normal = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            fixed, shifted, spread = normal.clone(), normal.clone(), normal.clone()
            fixed[:, :4] *= 32
            shifted[:, 4:8] *= 32
            spread[:, :1024:256] *= 32
            functions = {"bf16": lambda x: torch.nn.functional.linear(x, w), "int8": int8}
            functions.update({f"group-{g}": lambda x, group=g: grouped(x, group) for g in weights})
            functions.update({"group-128-packed": packed, "activation-group-128": activation_group,
                              "activation-group-128-loop": activation_group_loop})
            for distribution, x in (("normal", normal), ("fixed", fixed), ("shifted", shifted), ("spread", spread)):
                torch.testing.assert_close(packed(x), grouped(x, 128), atol=0, rtol=0)
                torch.testing.assert_close(activation_group(x), activation_group_loop(x),
                                           atol=0.008, rtol=0.008)
                ref = functions["bf16"](x).float()
                norm = ref.norm()
                for name, call in functions.items():
                    if name != "bf16":
                        error = ((call(x).float() - ref).norm() / norm).item()
                        errors.writerow((m, n, k, distribution, name, error))
            methods = {name: lambda call=call: call(spread) for name, call in functions.items()}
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
            for name, call in methods.items():
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                value = call()
                torch.cuda.synchronize()
                peaks[name] = torch.cuda.max_memory_allocated() - before
                del value
            graphs = {name: capture(call) for name, call in methods.items()}
            names = tuple(methods)
            for clock in ("graph-gpu", "eager-wall"):
                for repeat in range(len(names)):
                    i = (repeat + args.phase) % len(names)
                    for name in names[i:] + names[:i]:
                        call = graphs[name].replay if clock == "graph-gpu" else methods[name]
                        writer.writerow((m, n, k, name, clock, repeat + 1,
                                         round(sample(call, clock, 12, start, end), 4), peaks[name]))
            f.flush()
            print(m, n, k, "passed", flush=True)


if __name__ == "__main__":
    main()
