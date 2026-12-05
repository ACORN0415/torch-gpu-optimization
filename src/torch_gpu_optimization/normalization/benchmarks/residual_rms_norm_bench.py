"""Matched eager, compiled and prepared batched residual RMSNorm."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.normalization.residual_rms_norm import prepare_residual_rms_norm

EPS = 1e-6
SCALE = 0.22
SHAPES = ((1, 2048), (16, 4096), (128, 4096), (512, 2048), (3, 73), (512, 73), (2048, 256), (2048, 4096))
GROUPS = {"triton-rows2": 2, "triton-rows4": 4}
WARP_TILES = {f"triton-rows{rows}-w{warps}": (rows, warps)
              for rows in (1, 2, 4) for warps in (1, 2)}
METHODS = ("torch-eager", "torch-compiled", "torch-out", "triton-prepared", "triton-normalized", *GROUPS, *WARP_TILES)


def eager(update, residual, weight):
    combined = residual + update * SCALE
    fp32 = combined.float()
    normalized = fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + EPS)
    return combined, normalized.to(combined.dtype) * weight


def eager_normalized(update, residual, weight):
    return eager(update, residual, weight)[1]


def operands(shape, dtype):
    update = torch.randn(shape, device="cuda", dtype=dtype)
    residual = torch.randn_like(update)
    weight = torch.rand(shape[1], device="cuda", dtype=dtype) + 0.5
    return update, residual, weight


def check_edges(dtype):
    update, residual, weight = operands(SHAPES[4], dtype)
    combined, out = torch.empty_like(update), torch.empty_like(update)
    for count in (1, 2, 4):
        run = prepare_residual_rms_norm(update, residual, weight, scale=SCALE, combined=combined, out=out,
                                        rows_per_program=count)
        g = capture(run)
        update.mul_(0.25)
        residual.add_(0.125)
        weight.mul_(0.5)
        combined.fill_(float("nan"))
        out.fill_(float("nan"))
        g.replay()
        expected_sum, expected_norm = eager(update, residual, weight)
        torch.testing.assert_close(combined.view(torch.int16), expected_sum.view(torch.int16), atol=0, rtol=0)
        torch.testing.assert_close(out, expected_norm, atol=0.0, rtol=0.008)
    wide = operands((5, 8192), dtype)
    actual_sum, actual_norm = prepare_residual_rms_norm(*wide, scale=SCALE, rows_per_program=4)()
    expected_sum, expected_norm = eager(*wide)
    torch.testing.assert_close(actual_sum.view(torch.int16), expected_sum.view(torch.int16), atol=0, rtol=0)
    torch.testing.assert_close(actual_norm, expected_norm, atol=0.0, rtol=0.008)
    empty = prepare_residual_rms_norm(update[:0], residual[:0], weight)
    assert all(t.shape == (0, weight.numel()) for t in empty())
    try:
        prepare_residual_rms_norm(update, residual, weight, combined=residual)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted an aliased combined output")
    for scalars in ({"eps": 1e-50}, {"scale": 1e100}):
        try:
            prepare_residual_rms_norm(update, residual, weight, **scalars)
        except ValueError:
            continue
        raise AssertionError("Accepted a scalar outside the FP32 domain")


def check_normalized_edges(dtype):
    update, residual, weight = inputs = operands((3, 73), dtype)
    out = torch.empty_like(update)
    for rows_per_program in (1, 2, 4):
        run = prepare_residual_rms_norm(*inputs, scale=SCALE, return_combined=False, out=out,
                                        rows_per_program=rows_per_program)
        both = prepare_residual_rms_norm(*inputs, scale=SCALE, rows_per_program=rows_per_program)
        assert run() is out
        graph = capture(run)
        update.mul_(0.5)
        weight.mul_(0.5)
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out.view(torch.int16), both()[1].view(torch.int16), atol=0, rtol=0)
    empty = prepare_residual_rms_norm(update[:0], residual[:0], weight, return_combined=False)
    assert empty().shape == (0, 73)
    for invalid in ({"combined": torch.empty_like(update)}, {"out": residual}):
        try:
            prepare_residual_rms_norm(*inputs, return_combined=False, **invalid)
        except ValueError:
            continue
        raise AssertionError("Accepted a combined buffer or aliased output")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=METHODS)
    parser.add_argument("--profile-case", type=int, choices=range(len(SHAPES)), default=1)
    parser.add_argument("--profile-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--warp-sweep", action="store_true")
    parser.add_argument("--normalized-only", action="store_true")
    args = parser.parse_args()
    normalized_only = args.normalized_only or args.profile == "triton-normalized"
    if normalized_only and (args.warp_sweep or args.profile in (*GROUPS, *WARP_TILES)):
        parser.error("Normalized-only mode compares single-row variants")
    sweep_warps = args.warp_sweep or args.profile in WARP_TILES
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(962 + args.phase)
    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 2 * len(SHAPES))
    compiled = (torch.compile(eager_normalized if normalized_only else eager, fullgraph=True, dynamic=False,
                              options={"emulate_precision_casts": True})
                if args.profile in (None, "torch-compiled") else None)
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                phase=args.phase, profile=args.profile, scale=SCALE, epsilon=EPS, warp_sweep=sweep_warps, normalized_only=normalized_only,
                profile_shape=SHAPES[args.profile_case] if args.profile else None,
                profile_dtype=args.profile_dtype if args.profile else None,
                compiled_emulates_precision_casts=True,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with ((args.out / "latency.csv").open("w", newline="") as latency_file,
          (args.out / "quality.csv").open("w", newline="") as quality_file):
        latency = csv.writer(latency_file, lineterminator="\n")
        quality = csv.writer(quality_file, lineterminator="\n")
        latency.writerow(("rows", "width", "dtype", "clock", "method", "repeat", "us"))
        quality.writerow(("rows", "width", "dtype", "method", "sum_bit_differences", "max_abs_norm"))
        profile_dtype = torch.float16 if args.profile_dtype == "fp16" else torch.bfloat16
        for dtype in ((profile_dtype,) if args.profile else (torch.float16, torch.bfloat16)):
            check_edges(dtype)
            if normalized_only:
                check_normalized_edges(dtype)
            cases = (SHAPES[args.profile_case],) if args.profile else SHAPES[:-1]
            if normalized_only and not args.profile:
                cases = (SHAPES[0], SHAPES[1], SHAPES[3], SHAPES[-1])
            for rows, width in cases:
                update, residual, weight = inputs = operands((rows, width), dtype)
                staged, out = torch.empty_like(update), torch.empty_like(update)
                combined = staged if normalized_only else torch.empty_like(update)
                fp32, squares = torch.empty_like(update, dtype=torch.float32), torch.empty_like(update, dtype=torch.float32)
                inv = fp32.new_empty((rows, 1))

                def torch_out():
                    torch.mul(update, SCALE, out=staged)
                    torch.add(residual, staged, out=combined)
                    fp32.copy_(combined)
                    torch.square(fp32, out=squares)
                    torch.mean(squares, dim=-1, keepdim=True, out=inv)
                    inv.add_(EPS).rsqrt_()
                    fp32.mul_(inv)
                    out.copy_(fp32)
                    out.mul_(weight)
                    return out if normalized_only else (combined, out)

                methods = {
                    "torch-eager": lambda: eager(*inputs),
                    "torch-out": torch_out,
                    "triton-prepared": prepare_residual_rms_norm(*inputs, scale=SCALE),
                }
                if normalized_only:
                    both = methods["triton-prepared"]
                    methods["triton-prepared"] = lambda: both()[1]
                    methods["triton-normalized"] = prepare_residual_rms_norm(*inputs, scale=SCALE,
                                                                            return_combined=False)
                    methods["torch-eager"] = lambda: eager_normalized(*inputs)
                else:
                    for name, count in GROUPS.items():
                        methods[name] = prepare_residual_rms_norm(*inputs, scale=SCALE, rows_per_program=count)
                if sweep_warps:
                    for name, (count, warps) in WARP_TILES.items():
                        methods[name] = prepare_residual_rms_norm(*inputs, scale=SCALE,
                                                                  rows_per_program=count, num_warps=warps)
                if compiled is not None:
                    methods["torch-compiled"] = lambda: compiled(*inputs)
                expected_sum, expected_norm = eager(*inputs)
                for label, method in methods.items():
                    if normalized_only:
                        actual_norm = method()
                        sum_diff = ""
                    else:
                        actual_sum, actual_norm = method()
                        torch.testing.assert_close(actual_sum.view(torch.int16), expected_sum.view(torch.int16),
                                                   atol=0, rtol=0)
                        sum_diff = (actual_sum.view(torch.int16) != expected_sum.view(torch.int16)).sum().item()
                    torch.testing.assert_close(actual_norm, expected_norm, atol=0.01, rtol=0.015)
                    quality.writerow((rows, width, str(dtype), label, sum_diff,
                                      (actual_norm.float() - expected_norm.float()).abs().max().item()))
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
                graphs = {name: capture(method) for name, method in methods.items()}
                names = tuple(methods)
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(2 * len(names)):
                        offset = (repeat + args.phase) % len(names)
                        for name in names[offset:] + names[:offset]:
                            method = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            us = sample(method, clock, 12, start, end)
                            latency.writerow((rows, width, str(dtype), clock, name, repeat + 1, round(us, 4)))
                latency_file.flush()
                print(rows, width, dtype, "passed", flush=True)


if __name__ == "__main__":
    main()
