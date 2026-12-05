"""Benchmark prepared linear with fused bias against PyTorch linear and addmm."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_splitk import prepare_linear
from torch_gpu_optimization.linear.benchmarks.linear_splitk_bench import inputs

SHAPES = ((1, 512, 4096), (4, 1024, 8192), (16, 2048, 4096),
          (16, 4096, 4096), (32, 4096, 4096), (3, 65, 129))
BIAS_METHODS = ("torch-linear", "torch-addmm-out", "triton-separate-bias", "triton-fused-bias")
GELU_METHODS = ("torch-eager-gelu", "torch-compiled-gelu", "triton-separate-gelu", "triton-fused-gelu")


def torch_linear_gelu(a, weight, bias):
    return torch.nn.functional.gelu(torch.nn.functional.linear(a, weight, bias), approximate="tanh")


def check_edges(dtype):
    a, weight = inputs((3, 65, 129), dtype)
    bias = torch.rand((65,), device=a.device, dtype=dtype)
    out = a.new_empty((3, 65))
    run = prepare_linear(a, weight, bias=bias, out=out)
    assert run() is out
    graph = capture(run)
    a.mul_(0.5)
    bias.add_(0.25)
    out.fill_(float("nan"))
    graph.replay()
    expected = (a.double() @ weight.double().T + bias.double()).to(dtype)
    torch.testing.assert_close(out, expected, atol=0.008, rtol=0.008)
    run_zero = prepare_linear(a[:, :0].contiguous(), weight[:, :0].contiguous(), bias=bias, out=out)
    assert run_zero() is out
    torch.testing.assert_close(out, bias.expand_as(out), atol=0, rtol=0)
    assert prepare_linear(a[:0], weight, bias=bias)().shape == (0, 65)
    small = 2**(-12 if dtype == torch.float16 else -9)
    cancel_a = torch.tensor([[1, small]], device=a.device, dtype=dtype)
    cancel_weight = torch.ones_like(cancel_a)
    cancel_bias = torch.tensor([-1], device=a.device, dtype=dtype)
    cancel_result = prepare_linear(cancel_a, cancel_weight, bias=cancel_bias)()
    torch.testing.assert_close(cancel_result, torch.full_like(cancel_result, small), atol=0, rtol=0)
    rounded = prepare_linear(cancel_a, cancel_weight)().add_(cancel_bias)
    torch.testing.assert_close(rounded, torch.zeros_like(rounded), atol=0, rtol=0)
    for invalid_bias in (out[0], bias[:64], bias.float()):
        try:
            prepare_linear(a, weight, bias=invalid_bias, out=out)
        except ValueError:
            continue
        raise AssertionError("Invalid bias accepted")


def check_gelu_edges(dtype):
    a, weight = inputs((3, 65, 129), dtype)
    bias = torch.zeros((65,), device=a.device, dtype=dtype)
    out = a.new_empty((3, 65))
    for approximate in ("none", "tanh"):
        run = prepare_linear(a, weight, bias=bias, gelu=approximate, out=out)
        graph = capture(run)
        a.mul_(0.5)
        bias.add_(0.25)
        out.fill_(float("nan"))
        graph.replay()
        linear = (a.double() @ weight.double().T + bias.double()).to(dtype)
        expected = torch.nn.functional.gelu(linear, approximate=approximate)
        torch.testing.assert_close(out, expected, atol=0.008, rtol=0.008)
        zero_k = prepare_linear(a[:, :0].contiguous(), weight[:, :0].contiguous(), bias=bias,
                                gelu=approximate, out=out)
        assert zero_k() is out
        torch.testing.assert_close(out, torch.nn.functional.gelu(bias, approximate=approximate).expand_as(out),
                                   atol=0, rtol=0)
        no_bias = prepare_linear(a, weight, gelu=approximate, out=out)
        linear = (a.double() @ weight.double().T).to(dtype)
        torch.testing.assert_close(no_bias(), torch.nn.functional.gelu(linear, approximate=approximate),
                                   atol=0.008, rtol=0.008)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=(*BIAS_METHODS, *GELU_METHODS))
    parser.add_argument("--gelu", action="store_true")
    args = parser.parse_args()
    if args.gelu and args.profile in BIAS_METHODS:
        parser.error("A bias-only profile cannot be combined with --gelu")
    use_gelu = args.gelu or args.profile in GELU_METHODS
    compiled = (torch.compile(torch_linear_gelu, fullgraph=True, dynamic=False)
                if use_gelu and (not args.profile or args.profile == "torch-compiled-gelu") else None)
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(741 + args.phase)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                phase=args.phase, profile=args.profile, gelu=use_gelu, reduced_precision_reduction=False,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with ((args.out / "latency.csv").open("w", newline="") as stream,
          (args.out / "quality.csv").open("w", newline="") as quality_stream):
        writer = csv.writer(stream, lineterminator="\n")
        quality = csv.writer(quality_stream, lineterminator="\n")
        writer.writerow(("m", "n", "k", "dtype", "clock", "method", "repeat", "us"))
        quality.writerow(("m", "n", "k", "dtype", "method", "max_abs", "rms"))
        for dtype in ((torch.float16,) if args.profile else (torch.float16, torch.bfloat16)):
            check_edges(dtype)
            if use_gelu:
                check_gelu_edges(dtype)
            cases = (SHAPES[2],) if args.profile else SHAPES
            if use_gelu and not args.profile:
                cases = (SHAPES[0], SHAPES[2], SHAPES[3], SHAPES[-1])
            for m, n, k in cases:
                a, weight = inputs((m, n, k), dtype)
                bias = torch.randn((n,), device=a.device, dtype=dtype)
                transposed = weight.T
                torch_out, separate_out, fused_out = (a.new_empty((m, n)) for _ in range(3))
                gemm = prepare_linear(a, weight, out=separate_out)
                fused = prepare_linear(a, weight, bias=bias, out=fused_out)

                methods = {
                    "torch-linear": lambda: torch.nn.functional.linear(a, weight, bias),
                    "torch-addmm-out": lambda: torch.addmm(bias, a, transposed, out=torch_out),
                    "triton-separate-bias": lambda: gemm().add_(bias),
                    "triton-fused-bias": fused,
                }
                reference = (a.double() @ weight.double().T + bias.double()).to(dtype)
                if use_gelu:
                    activation_out = a.new_empty((m, n))

                    def separate_gelu():
                        base = fused()
                        return torch.ops.aten.gelu.out(base, approximate="tanh", out=activation_out)

                    methods = {
                        "torch-eager-gelu": lambda: torch_linear_gelu(a, weight, bias),
                        "triton-separate-gelu": separate_gelu,
                        "triton-fused-gelu": prepare_linear(a, weight, bias=bias, gelu="tanh",
                                                            out=a.new_empty((m, n))),
                    }
                    if compiled is not None:
                        methods["torch-compiled-gelu"] = lambda: compiled(a, weight, bias)
                    reference = torch.nn.functional.gelu(reference.double(), approximate="tanh").to(dtype)
                tol = 0.002 if dtype == torch.float16 else 0.016
                for name, run in methods.items():
                    result = run()
                    torch.testing.assert_close(result, reference, atol=tol, rtol=tol)
                    error = result.float() - reference.float()
                    quality.writerow((m, n, k, str(dtype), name, error.abs().max().item(),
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
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(2 * len(names)):
                        shift = (repeat + args.phase) % len(names)
                        for name in names[shift:] + names[:shift]:
                            call = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            elapsed = sample(call, clock, 12, start, end)
                            writer.writerow((m, n, k, str(dtype), clock, name, repeat + 1, round(elapsed, 4)))
                print(m, n, k, dtype, "passed", flush=True)


if __name__ == "__main__":
    main()
