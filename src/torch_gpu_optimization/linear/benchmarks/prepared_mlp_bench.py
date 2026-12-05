"""Benchmark a reusable two-layer Linear–GELU–Linear CUDA inference block."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_splitk import prepare_linear
from torch_gpu_optimization.linear.prepared_mlp import prepare_mlp

SHAPES = ((1, 2048, 4096, 2048), (16, 2048, 4096, 2048),
          (16, 4096, 2048, 4096), (3, 127, 65, 79))
TILES = {f"up{u}-down{d}": (u, d) for u in (16, 32, 64) for d in (16, 32, 64) if (u, d) != (32, 32)}
METHODS = ("torch-eager", "torch-compiled", "torch-out", "triton-separate", "triton-mlp", "triton-separate-residual")


def eager(a, up_weight, down_weight, up_bias, down_bias, residual=None):
    hidden = torch.nn.functional.linear(a, up_weight, up_bias)
    activated = torch.nn.functional.gelu(hidden, approximate="tanh")
    result = torch.nn.functional.linear(activated, down_weight, down_bias)
    return result if residual is None else result + residual


def make_inputs(shape, dtype):
    m, d, h, n = shape
    a = torch.randn((m, d), device="cuda", dtype=dtype)
    up = torch.randn((h, d), device="cuda", dtype=dtype) / d**0.5
    down = torch.randn((n, h), device="cuda", dtype=dtype) / h**0.5
    u = torch.randn((h,), device="cuda", dtype=dtype)
    v = torch.randn((n,), device="cuda", dtype=dtype)
    return a, up, down, u, v


def reference(a, up, down, u, v, residual=None):
    dtype = a.dtype
    hidden = (a.double() @ up.double().T + u.double()).to(dtype)
    hidden = torch.nn.functional.gelu(hidden.double(), approximate="tanh").to(dtype)
    output = (hidden.double() @ down.double().T + v.double()).to(dtype)
    return output if residual is None else (output.double() + residual.double()).to(dtype)


def check_edges(dtype, use_residual=False):
    args = make_inputs(SHAPES[-1], dtype)
    a, up, down, u, v = args
    out = a.new_empty((a.size(0), down.size(0)))
    residual = torch.randn_like(out) if use_residual else None
    run = prepare_mlp(a, up, down, up_bias=u, down_bias=v, residual=residual, out=out)
    assert run() is out
    graph = capture(run)
    a.add_(0.25)
    u.mul_(0.5)
    v.add_(0.125)
    if residual is not None:
        residual.mul_(0.5)
    out.fill_(float("nan"))
    graph.replay()
    tol = 0.003 if dtype == torch.float16 else 0.025
    torch.testing.assert_close(out, reference(*args, residual), atol=tol, rtol=tol)
    if residual is not None:
        separate = prepare_mlp(a, up, down, up_bias=u, down_bias=v)().add_(residual)
        torch.testing.assert_close(out.view(torch.int16), separate.view(torch.int16), atol=0, rtol=0)
        zero_input = a[:, :0].contiguous()
        zero_weight = down[:, :0].contiguous()
        negative_zero = torch.full_like(residual, -0.0)
        zero_result = prepare_linear(zero_input, zero_weight, residual=negative_zero)()
        torch.testing.assert_close(zero_result.view(torch.int16), torch.zeros_like(zero_result).view(torch.int16),
                                   atol=0, rtol=0)
        try:
            prepare_mlp(a, up, down, up_bias=u, down_bias=v, residual=residual, out=residual)
        except ValueError:
            pass
        else:
            raise AssertionError("MLP accepted an output alias of its residual")
    square = make_inputs((3, 79, 65, 79), dtype)
    try:
        prepare_mlp(*square[:3], up_bias=square[3], down_bias=square[4], out=square[0])
    except ValueError:
        pass
    else:
        raise AssertionError("MLP accepted an output alias of its input")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=(*METHODS, *TILES))
    parser.add_argument("--tile-sweep", action="store_true")
    parser.add_argument("--profile-case", type=int, choices=range(len(SHAPES)), default=2)
    parser.add_argument("--profile-dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--residual", action="store_true")
    args = parser.parse_args()
    tune_tiles = args.tile_sweep or args.profile in TILES
    use_residual = args.residual or args.profile == "triton-separate-residual"
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(853 + args.phase)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    compiled = (torch.compile(eager, dynamic=False, fullgraph=True)
                if args.profile in (None, "torch-compiled") else None)
    environment = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                       triton=triton.__version__, phase=args.phase, profile=args.profile,
                       reduced_precision_reduction=False, residual=use_residual, tile_sweep=tune_tiles,
                       profiled_shape=SHAPES[args.profile_case] if args.profile else None,
                       profiled_dtype=args.profile_dtype if args.profile else None,
                       commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with ((args.out / "latency.csv").open("w", newline="") as latency_stream,
          (args.out / "quality.csv").open("w", newline="") as quality_stream):
        latency = csv.writer(latency_stream, lineterminator="\n")
        quality = csv.writer(quality_stream, lineterminator="\n")
        latency.writerow(("m", "d", "h", "n", "dtype", "clock", "method", "repeat", "us", "hidden_bytes"))
        quality.writerow(("m", "d", "h", "n", "dtype", "method", "max_abs", "rms"))
        profile_dtype = torch.float16 if args.profile_dtype == "fp16" else torch.bfloat16
        for dtype in ((profile_dtype,) if args.profile else (torch.float16, torch.bfloat16)):
            check_edges(dtype, use_residual)
            for shape in ((SHAPES[args.profile_case],) if args.profile else SHAPES):
                m, d, h, n = shape
                operands = make_inputs(shape, dtype)
                a, up, down, u, v = operands
                residual = a.new_empty((m, n)).normal_() if use_residual else None
                operands = (*operands, residual)
                up_t, down_t = up.T, down.T
                first = a.new_empty((m, h))
                torch_out = a.new_empty((m, n))
                triton_first = torch.empty_like(first)
                up_run = prepare_linear(a, up, bias=u, out=triton_first)
                down_run = prepare_linear(triton_first, down, bias=v, out=a.new_empty((m, n)))

                def torch_reuse():
                    torch.addmm(u, a, up_t, out=first)
                    torch.ops.aten.gelu.out(first, approximate="tanh", out=first)
                    result = torch.addmm(v, first, down_t, out=torch_out)
                    return result if residual is None else result.add_(residual)

                def triton_separate():
                    torch.ops.aten.gelu.out(up_run(), approximate="tanh", out=triton_first)
                    result = down_run()
                    return result if residual is None else result.add_(residual)

                methods = {
                    "torch-eager": lambda: eager(*operands),
                    "torch-out": torch_reuse,
                    "triton-separate": triton_separate,
                    "triton-mlp": prepare_mlp(a, up, down, up_bias=u, down_bias=v,
                                              residual=residual, out=a.new_empty((m, n))),
                }
                if use_residual:
                    prepared = prepare_mlp(a, up, down, up_bias=u, down_bias=v, out=a.new_empty((m, n)))
                    methods["triton-separate-residual"] = lambda: prepared().add_(residual)
                if tune_tiles:
                    for name, (up_tile, down_tile) in TILES.items():
                        methods[name] = prepare_mlp(a, up, down, up_bias=u, down_bias=v, residual=residual,
                                                    up_tile_n=up_tile, down_tile_n=down_tile)
                if compiled is not None:
                    methods["torch-compiled"] = lambda: compiled(*operands)
                expected = reference(*operands)
                tol = 0.003 if dtype == torch.float16 else 0.025
                for name, method in methods.items():
                    result = method()
                    torch.testing.assert_close(result, expected, atol=tol, rtol=tol)
                    error = result.float() - expected.float()
                    quality.writerow((*shape, str(dtype), name, error.abs().max().item(),
                                      error.square().mean().sqrt().item()))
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
                names = tuple(methods)
                hidden = m * h * a.element_size()
                buffers = {"torch-out": hidden, "triton-separate": hidden, "triton-mlp": hidden,
                           "triton-separate-residual": hidden}
                if tune_tiles:
                    buffers.update(dict.fromkeys(TILES, hidden))
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(2 * len(names)):
                        shift = (args.phase + repeat) % len(names)
                        for name in names[shift:] + names[:shift]:
                            call = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            elapsed = sample(call, clock, 12, start, end)
                            latency.writerow((*shape, str(dtype), clock, name, repeat + 1, round(elapsed, 4),
                                              buffers.get(name, "")))
                latency_stream.flush()
                print(shape, dtype, "passed", flush=True)


if __name__ == "__main__":
    main()
