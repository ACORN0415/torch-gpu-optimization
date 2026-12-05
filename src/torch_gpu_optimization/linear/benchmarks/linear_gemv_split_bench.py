"""Compare split SIMT GEMV with cuBLAS and Tensor Core linear at M=1."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_gemv_split import linear_gemv_split
from torch_gpu_optimization.linear.linear_splitk import linear_splitk
from torch_gpu_optimization.linear.benchmarks.linear_splitk_bench import inputs

CONFIGS = {f"r{r}-b{b}-s{s}-w{w}": (r, b, s, w) for r, b, s, w in (
    (1, 256, 4, 4), (1, 512, 8, 4), (1, 1024, 16, 4),
    (2, 256, 8, 4), (2, 512, 16, 4), (4, 512, 8, 4),
    (4, 512, 16, 4), (4, 512, 32, 4), (4, 1024, 8, 4),
    (4, 256, 8, 2), (8, 512, 16, 4), (4, 512, 1, 4),
)}
SPLITS = (4, 16, 64, 128)
HOLDOUT_CASES = ((67, 131077), (193, 65543), (513, 8209), (4033, 4097))
CASES = ((63, 131075), (64, 131072), (191, 65539), (512, 8192), (4096, 4096))


def check_edges():
    for dtype in (torch.float16, torch.bfloat16):
        a, w = inputs((1, 3, 259), dtype)
        out = a.new_empty((1, 3))

        def run():
            return linear_gemv_split(a, w, splits=16, rows_per_cta=4, out=out)

        assert run() is out
        graph = capture(run)
        a.mul_(0.5)
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, (a.double() @ w.double().T).to(dtype), atol=0.008, rtol=0.008)
        torch.testing.assert_close(linear_gemv_split(a[:, :0].contiguous(), w[:, :0].contiguous()),
                                   torch.zeros_like(out), atol=0, rtol=0)
        assert linear_gemv_split(a, w[:0]).shape == (1, 0)
    print("SIMT GEMV odd tails, empty splits, zero dimensions, out and Graph replay passed", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=("torch", *CONFIGS, *(f"k{s}" for s in SPLITS)))
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--profile-case", type=int, choices=range(len(CASES)), default=0)
    args = parser.parse_args()
    cases = HOLDOUT_CASES if args.holdout else CASES
    if args.profile and args.profile_case >= len(cases):
        parser.error("Profile case index is outside the selected shapes")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(8551 + args.phase)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    check_edges()
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               phase=args.phase, holdout=args.holdout, profile=args.profile, profile_case=args.profile_case if args.profile else None,
               reduced_precision_reduction=False,
               commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with ((args.out / "latency.csv").open("w", newline="") as file,
          (args.out / "quality.csv").open("w", newline="") as quality_file):
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("n", "k", "dtype", "clock", "method", "repeat", "us", "workspace_bytes"))
        quality = csv.writer(quality_file, lineterminator="\n")
        quality.writerow(("n", "k", "dtype", "method", "max_abs"))
        for dtype in ((torch.float16,) if args.profile else (torch.float16, torch.bfloat16)):
            for n, k in ((cases[args.profile_case],) if args.profile else cases):
                a, w = inputs((1, n, k), dtype)
                methods = {"torch": lambda: torch.nn.functional.linear(a, w)}
                methods.update({f"k{s}": lambda s=s: linear_splitk(a, w, splits=s) for s in SPLITS})
                configs = CONFIGS
                if args.holdout and not args.profile:
                    selected = "r2-b512-s16-w4" if k >= 65536 else "r4-b512-s1-w4"
                    configs = {selected: CONFIGS[selected]}
                methods.update({
                    name: lambda r=r, b=b, s=s, warps=warps: linear_gemv_split(
                        a, w, splits=s, rows_per_cta=r, block_k=b, num_warps=warps,
                    )
                    for name, (r, b, s, warps) in configs.items()
                })
                expected = (a.double() @ w.double().T).to(dtype)
                tol = 0.002 if dtype == torch.float16 else 0.008
                for name in ((args.profile,) if args.profile else methods):
                    actual = methods[name]()
                    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
                    quality.writerow((n, k, str(dtype), name, (actual.float()-expected.float()).abs().max().item()))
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
                    for repeat in range(len(names)):
                        pivot = (args.phase + repeat) % len(names)
                        for name in names[pivot:] + names[:pivot]:
                            run = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            splits = CONFIGS[name][2] if name in CONFIGS else int(name[1:]) if name.startswith("k") else 1
                            workspace = splits * n * 4 if splits > 1 else 0
                            writer.writerow((n, k, str(dtype), clock, name, repeat + 1,
                                             round(sample(run, clock, 8, start, end), 4), workspace))
                file.flush()
                quality_file.flush()
                print(n, k, dtype, "passed", flush=True)


if __name__ == "__main__":
    main()
