"""Compare packed Triton and CUTLASS SIMT with fixed K bounds and one reducer."""

import argparse
import csv
import ctypes
from functools import partial
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import subprocess

import torch
import triton

from torch_gpu_optimization._paths import REPO_ROOT
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.linear.benchmarks.linear_ieee_bench import DTYPES, shape_arg
from torch_gpu_optimization.linear.linear_ieee import (
    _ieee_partials, _sum_partials_in_order, pack_linear_ieee_weight, prepare_linear_ieee,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import timed_eager
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


CUTLASS_PIN = "afa1772203677c5118fcd82537a9c8fefbcc7008"
DEFAULT_TILES = {
    "triton-32x16-w4": (16, 32, 16, 4),
    "triton-32x32-w2": (16, 32, 32, 2),
    "triton-64x32-w2": (16, 64, 32, 2),
    "triton-128x16-w2": (16, 128, 16, 2),
    "triton-128x32-w4": (16, 128, 32, 4),
}
METHODS = ("cutlass-simt", "triton-policy", *DEFAULT_TILES)
TILES = {
    **DEFAULT_TILES,
    "triton-16x16-w2": (16, 16, 16, 2),
    "triton-32x16-w2": (16, 32, 16, 2),
    "triton-64x16-w2": (16, 64, 16, 2),
    "triton-64x16-w4": (16, 64, 16, 4),
    "triton-128x16-w4": (16, 128, 16, 4),
    "triton-8x32x16-w2": (8, 32, 16, 2),
    "triton-8x64x16-w2": (8, 64, 16, 2),
    "triton-8x64x16-w4": (8, 64, 16, 4),
    "triton-32x32x16-w4": (32, 32, 16, 4),
    "triton-32x64x16-w4": (32, 64, 16, 4),
}
PITCHED_METHODS = ("cutlass-pitched", "triton-pitched-masked", "triton-pitched-policy")


class CutlassPartials:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library.resolve()))
        self.launch = self.library.cutlass_ieee_partials
        pointer = ctypes.c_void_p
        self.launch.argtypes = [ctypes.c_int, pointer, pointer, pointer, *([ctypes.c_int] * 6), pointer]
        self.launch.restype = ctypes.c_int

    def bind(self, a, weight, partials, span):
        n, k = weight.shape
        dtype = {torch.float16: 0, torch.bfloat16: 1, torch.float32: 2}[weight.dtype]
        addresses = (a, weight, partials)

        def submit():
            with torch.cuda.device(a.device):
                status = self.launch(dtype, *(tensor.data_ptr() for tensor in addresses),
                                     a.shape[0], n, k, a.stride(0), weight.stride(1), span,
                                     torch.cuda.current_stream(a.device).cuda_stream)
            if status:
                raise RuntimeError(f"CUTLASS SIMT partial launch failed with CUDA status {status}")

        return submit


def create_methods(a, weight, span, cutlass, names):
    m, k = a.shape
    n = weight.shape[0]
    splits = triton.cdiv(k, span)
    methods = {}
    pitched = None
    if any(name in PITCHED_METHODS for name in names):
        pitched = pack_linear_ieee_weight(weight, align_columns=True)
    for name in names:
        operand = pitched if name in PITCHED_METHODS else weight
        if name in ("triton-policy", "triton-pitched-policy"):
            methods[name] = (prepare_linear_ieee(a, operand, split_k=span), None)
            continue

        output = a.new_empty((m, n))
        partials = a.new_empty((splits, m, n)) if splits > 1 else output
        if name in ("cutlass-simt", "cutlass-pitched"):
            producer = cutlass.bind(a, operand, partials, span)
        else:
            bm, bn, bk, warps = TILES["triton-128x16-w2"] if name == "triton-pitched-masked" else TILES[name]
            grid = (triton.cdiv(m, bm), triton.cdiv(n, bn), splits)
            producer = partial(_ieee_partials[grid], a, operand, partials, m, n, k, a.stride(0), operand.stride(1),
                               bm, bn, bk, span, PACKED_WEIGHT=True, num_warps=warps, num_stages=1)

        def run(produce=producer, parts=partials, out=output):
            produce()
            if splits > 1:
                _sum_partials_in_order[(triton.cdiv(m * n, 128),)](
                    parts, out, m * n, splits, 128, num_warps=4,
                )
            return out

        methods[name] = (run, partials)
    return methods


def differences(a, b):
    return (a.view(torch.int32) != b.view(torch.int32)).sum().item()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--shapes", nargs="+", type=shape_arg, default=(
        (1, 1024, 1024), (1, 4096, 4096), (2, 4096, 4096), (4, 2049, 2051),
        (8, 4096, 4096), (9, 2049, 2051), (17, 1024, 1024), (32, 4096, 4096),
    ))
    parser.add_argument("--dtypes", nargs="+", choices=DTYPES, default=tuple(DTYPES))
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2, 3))
    available = ("cutlass-simt", "triton-policy", *TILES, *PITCHED_METHODS)
    parser.add_argument("--methods", nargs="+", choices=available, default=METHODS)
    parser.add_argument("--distribution", choices=("normal", "uniform"), default="normal")
    parser.add_argument("--split-k", type=int, default=512, choices=(128, 256, 512, 1024, 2048))
    parser.add_argument("--order-seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--profile", choices=available)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if (args.profile is None) == (args.out is None) or min(args.rounds, args.calls) < 1:
        parser.error("choose output or profile and positive timing repetitions")
    if args.profile and any(len(x) != 1 for x in (args.shapes, args.dtypes, args.seeds)):
        parser.error("profiling uses one shape, dtype and seed")
    names = (args.profile,) if args.profile else tuple(dict.fromkeys(("cutlass-simt", "triton-32x16-w4", *args.methods)))
    min_bn = min((TILES[name][1] for name in names if name in TILES), default=32)
    if any(max(m, n, k) >= 2**31 or triton.cdiv(m, 16) > 65_535
           or triton.cdiv(n, min_bn) > 65_535 or triton.cdiv(k, args.split_k) > 65_535
           for m, n, k in args.shapes):
        parser.error("shape exceeds the comparison kernels' index or grid limit")
    torch.set_num_threads(2)
    cutlass = CutlassPartials(args.library)
    records = []
    for m, n, k in args.shapes:
        for dtype in args.dtypes:
            for seed in args.seeds:
                generator = torch.Generator().manual_seed(seed)
                if args.distribution == "normal":
                    a_host = torch.randn((m, k), generator=generator) * k**-0.5
                    weight_host = torch.randn((n, k), generator=generator)
                else:
                    scale = k**-0.5
                    a_host = torch.empty((m, k)).uniform_(-scale, scale, generator=generator)
                    weight_host = torch.empty((n, k)).uniform_(-0.5, 0.5, generator=generator)
                a = a_host.cuda()
                weight = pack_linear_ieee_weight(weight_host.to(device="cuda", dtype=DTYPES[dtype]))
                del a_host, weight_host
                methods = create_methods(a, weight, args.split_k, cutlass, names)
                outputs = {name: run() for name, (run, _) in methods.items()}
                torch.cuda.synchronize()
                if args.profile:
                    profile(methods[args.profile][0], True)
                    return

                columns = torch.linspace(0, n - 1, min(n, 64), dtype=torch.int64, device="cuda")
                expected = a.double() @ weight[columns].double().T
                reference = outputs["triton-32x16-w4"]
                partial_reference = methods["triton-32x16-w4"][1]
                initial = {name: differences(value, reference) for name, value in outputs.items()}
                initial_partials = {name: (differences(parts, partial_reference) if parts is not None else None)
                                    for name, (_, parts) in methods.items()}
                for value in outputs.values():
                    torch.testing.assert_close(value[:, columns].double(), expected, rtol=3e-5, atol=4e-6)

                graphs = {name: capture(partial(repeat, run, args.calls))[0]
                          for name, (run, _) in methods.items()}
                a.neg_()
                for name, graph in graphs.items():
                    outputs[name].fill_(float("nan"))
                    graph.replay()
                    torch.testing.assert_close(outputs[name][:, columns].double(), -expected, rtol=3e-5, atol=4e-6)
                replay = {name: differences(value, reference) for name, value in outputs.items()}
                ordered = list(methods)
                rng = random.Random(seed + args.order_seed)
                for clock in ("graph-gpu", "eager-wall"):
                    samples = {name: [] for name in methods}
                    for _ in range(args.rounds):
                        rng.shuffle(ordered)
                        for name in ordered:
                            elapsed = (timed_replay(graphs[name], args.calls) if clock == "graph-gpu"
                                       else timed_eager(methods[name][0], args.calls))
                            samples[name].append(elapsed)
                    for name, values in samples.items():
                        records.append(dict(m=m, n=n, k=k, dtype=dtype, seed=seed, split_k=args.split_k, clock=clock,
                            method=name, median_us=median(values), rounds_us=" ".join(f"{value:.5f}" for value in values),
                            output_differences=initial[name], replay_differences=replay[name],
                            partial_differences=initial_partials[name],
                            scratch_bytes=4 * m * n * triton.cdiv(k, args.split_k) if k > args.split_k else 0,
                            packed_padding_bytes=(triton.cdiv(n, 128) * 128 - n) * k * weight.element_size()
                            if name in PITCHED_METHODS else 0))
                print(f"{m}x{n}x{k} {dtype} seed={seed}: FP64 and replay checked", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    paths = (Path(__file__).resolve(), REPO_ROOT / "src/torch_gpu_optimization/linear/linear_ieee.py",
             REPO_ROOT / "src/torch_gpu_optimization/linear/native/cutlass_ieee_partials.cu")
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO_ROOT).strip(),
        source_sha256={str(path.relative_to(REPO_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        cutlass_commit=CUTLASS_PIN, library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        gpu=torch.cuda.get_device_name(), compute_capability=torch.cuda.get_device_capability(),
        torch=str(torch.__version__), triton=triton.__version__, shapes=args.shapes, dtypes=args.dtypes, seeds=args.seeds,
        rounds=args.rounds, calls=args.calls, split_k=args.split_k, order_seed=args.order_seed, methods=names,
        distribution=args.distribution,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
