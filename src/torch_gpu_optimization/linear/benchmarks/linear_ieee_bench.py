"""Compare register upcast with matched or cuBLAS FP32 matrix multiplication."""

import argparse
import csv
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
from torch_gpu_optimization.linear.linear_ieee import pack_linear_ieee_weight, prepare_linear_ieee
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import timed_eager
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


METHODS = ("fused-ieee", "copy-ieee", "torch-cached", "torch-cast")
PACKED = "packed-ieee"
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def shape_arg(value):
    try:
        m, n, k = (int(dim) for dim in value.lower().split("x"))
        if min(m, n, k) < 1:
            raise ValueError
        return m, n, k
    except ValueError as error:
        raise argparse.ArgumentTypeError("Expected positive MxNxK dimensions") from error


def methods_for(a, weight, split_k, use_packed):
    m, k = a.shape
    n = weight.shape[0]
    a_out, copy_out, cached_out, torch_out = [a.new_empty((m, n)) for _ in METHODS]
    copy = torch.empty_like(weight, dtype=torch.float32, memory_format=torch.contiguous_format)
    cached = weight.float()
    run_fused = prepare_linear_ieee(a, weight, split_k=split_k, out=a_out)
    run_copied = prepare_linear_ieee(a, copy, split_k=split_k, out=copy_out)

    def cast_then_ieee():
        copy.copy_(weight)
        return run_copied()

    def torch_materialize():
        return torch.mm(a, weight.float().T, out=torch_out)

    methods = dict(zip(METHODS, (run_fused, cast_then_ieee,
                                 partial(torch.mm, a, cached.T, out=cached_out), torch_materialize)))
    scratch = 4 * m * n * triton.cdiv(k, split_k) if k > split_k else 0
    resident = dict(zip(METHODS, (scratch, scratch + copy.nbytes, cached.nbytes, 0)))
    pack_us = pack_peak = pack_bytes = 0
    if use_packed:
        pack = partial(pack_linear_ieee_weight, weight)
        pack()
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        packed = pack()
        torch.cuda.synchronize()
        pack_peak = torch.cuda.max_memory_allocated() - allocated
        pack_us = median(timed_eager(pack, 1) for _ in range(9))
        pack_bytes = packed.nbytes if packed.data_ptr() != weight.data_ptr() else 0
        methods[PACKED] = prepare_linear_ieee(a, packed, split_k=split_k)
        resident[PACKED] = scratch
    return methods, resident, (pack_us, pack_peak, pack_bytes)


def digest(tensor):
    return hashlib.sha256(tensor.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", type=shape_arg,
                        default=((1, 1024, 1024), (4, 2048, 2051), (17, 1024, 1024), (8, 4096, 4096)))
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=tuple(DTYPES))
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--order-seed", type=int, default=0)
    parser.add_argument("--split-k", type=int, choices=(128, 256, 512, 1024, 2048), default=512)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--packed", action="store_true", help="Include weights with K-by-N backing storage")
    parser.add_argument("--profile", choices=(*METHODS, PACKED))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or min(args.calls, args.rounds) < 1:
        parser.error("choose output CSV or one profiler method and positive repeats")
    if args.profile and any(len(x) != 1 for x in (args.shapes, args.seeds, args.dtypes)):
        parser.error("profiling uses one shape, seed and dtype")

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    records = []
    for m, n, k in args.shapes:
        for dtype in args.dtypes:
            for seed in args.seeds:
                rng = torch.Generator().manual_seed(seed)
                a = (torch.randn((m, k), generator=rng) * k**-0.5).cuda()
                w = torch.randn((n, k), generator=rng).to(dtype=DTYPES[dtype], device="cuda")
                methods, resident, packing = methods_for(a, w, args.split_k, args.packed or args.profile == PACKED)
                if args.profile:
                    method = methods[args.profile]
                    method()
                    torch.cuda.synchronize()
                    profile(method, True)
                    return

                columns = torch.linspace(0, n - 1, min(n, 64), dtype=torch.int64, device="cuda")
                ref = a.double() @ w[columns].double().T

                def check(result, expected):
                    torch.testing.assert_close(result[:, columns].double(), expected, atol=4e-6, rtol=3e-5)

                graphs, outputs, temporary = {}, {}, {}
                for name, run in methods.items():
                    candidate = run()
                    check(candidate, ref)
                    torch.cuda.synchronize()
                    allocated = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    run()
                    torch.cuda.synchronize()
                    temporary[name] = torch.cuda.max_memory_allocated() - allocated
                    outputs[name] = candidate
                    graphs[name] = capture(partial(repeat, run, args.calls))
                baseline = outputs["fused-ieee"]
                torch.testing.assert_close(baseline.view(torch.int32), outputs["copy-ieee"].view(torch.int32), atol=0, rtol=0)
                if PACKED in outputs:
                    torch.testing.assert_close(baseline.view(torch.int32), outputs[PACKED].view(torch.int32), atol=0, rtol=0)
                one_row = prepare_linear_ieee(a[:1], w, split_k=args.split_k)()
                torch.testing.assert_close(baseline[:1].view(torch.int32), one_row.view(torch.int32), atol=0, rtol=0)
                output_hash = digest(baseline)
                a.neg_()
                for graph, output in graphs.values():
                    output.fill_(float("nan"))
                    graph.replay()
                    check(output, -ref)
                torch.testing.assert_close(graphs["fused-ieee"][1].view(torch.int32),
                                           graphs["copy-ieee"][1].view(torch.int32), atol=0, rtol=0)

                if PACKED in graphs:
                    torch.testing.assert_close(graphs["fused-ieee"][1].view(torch.int32),
                                               graphs[PACKED][1].view(torch.int32), atol=0, rtol=0)
                timing_order = random.Random(seed + args.order_seed)
                names = list(methods)
                for clock in ("graph-gpu", "eager-wall"):
                    samples = {name: [] for name in methods}
                    for _ in range(args.rounds):
                        timing_order.shuffle(names)
                        for name in names:
                            value = (timed_replay(graphs[name][0], args.calls) if clock == "graph-gpu"
                                     else timed_eager(methods[name], args.calls))
                            samples[name].append(value)
                    for name, values in samples.items():
                        records.append(dict(m=m, n=n, k=k, dtype=dtype, seed=seed, split_k=args.split_k,
                                            method=name, clock=clock, median_us=median(values),
                                            rounds_us=" ".join(f"{value:.5f}" for value in values),
                                            extra_resident_bytes=resident[name], temporary_bytes=temporary[name],
                                            pack_us=packing[0] if name == PACKED else 0,
                                            pack_peak_bytes=packing[1] if name == PACKED else 0,
                                            retained_original_extra_bytes=packing[2] if name == PACKED else 0,
                                            fused_ieee_sha256=output_hash))
                print(f"{m}x{n}x{k} {dtype} seed={seed}: precision and replay passed", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    sources = (Path(__file__).resolve(), Path(__file__).resolve().parents[1] / "linear_ieee.py")
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=REPO_ROOT).strip(),
        source_sha256={str(source.relative_to(REPO_ROOT)): hashlib.sha256(source.read_bytes()).hexdigest()
                       for source in sources},
        torch=str(torch.__version__), triton=triton.__version__, gpu=torch.cuda.get_device_name(),
        compute_capability=torch.cuda.get_device_capability(), shapes=args.shapes, dtypes=args.dtypes,
        seeds=args.seeds, rounds=args.rounds, calls=args.calls, split_k=args.split_k, order_seed=args.order_seed,
        packed=args.packed,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True,
        ).splitlines(),
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
