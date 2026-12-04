"""Compare fused SDDMM and row softmax against two materialized paths."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter

import torch
import triton

from grouped_gemm_schedule_bench import capture, sample
from sparse_row_softmax import csr_row_softmax, make_row_buckets, sampled_csr_softmax, sampled_csr_softmax_bucketed
from sparse_sddmm import sampled_dot, sampled_dot_csr
from sparse_sddmm_reorder_bench import reference, synthetic
from sparse_spmm_locality_bench import load_matrix

METHODS = ("edge-then-softmax", "csr-then-softmax", "fused")
BUCKET_METHODS = ("active", "bucketed", "dispatch")


def expected_probabilities(a, b, rows, cols, degrees):
    if not cols.numel():
        return torch.empty_like(cols, dtype=torch.float32)
    logits = reference(a, b, rows, cols).double() * a.shape[1]**-0.5
    maxima = torch.segment_reduce(logits, "max", lengths=degrees, initial=-float("inf"))
    numerators = (logits - maxima[rows]).exp()
    denom = torch.segment_reduce(numerators, "sum", lengths=degrees)
    return (numerators / denom[rows]).float()


def check_edges():
    degrees = torch.tensor([0, 1, 5, 0, 17], dtype=torch.int32)
    offsets = torch.cat((degrees.new_zeros(1), degrees.cumsum(0, dtype=torch.int32))).cuda()
    cols = torch.cat([torch.arange(n, dtype=torch.int32) for n in degrees.tolist()]).cuda()
    rows = torch.arange(len(degrees), dtype=torch.int32).repeat_interleave(degrees).cuda()
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        a, b = (torch.randn((n, 73), device="cuda", dtype=dtype) for n in (5, 18))
        run = lambda: sampled_csr_softmax(a, b, offsets, cols, 17)
        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run()
        a.mul_(8)
        result.fill_(float("nan"))
        graph.replay()
        expected = expected_probabilities(a, b, rows, cols, degrees.cuda())
        torch.testing.assert_close(result, expected, atol=2e-6, rtol=2e-5)
        assert sampled_csr_softmax(a[:0], b, offsets[:1], cols[:0], 0).numel() == 0
        print(dtype, "empty rows, odd feature width, stable softmax and replay passed", flush=True)


def check_wide_fallback():
    a = torch.zeros((1, 128), dtype=torch.bfloat16, device="cuda")
    b = torch.ones((513, 128), dtype=a.dtype, device=a.device)
    offsets = torch.tensor([0, 513], dtype=torch.int32, device=a.device)
    cols = torch.arange(513, dtype=torch.int32, device=a.device)
    result = sampled_csr_softmax(a, b, offsets, cols, 513)
    torch.testing.assert_close(result, torch.full_like(result, 1 / 513))
    try:
        csr_row_softmax(result, offsets, 513, scale=1e100)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted a scale exceeding FP32")
    print("Degree 513 two-pass fallback and FP32 scale validation passed", flush=True)


def check_bucket_edges():
    degrees = torch.tensor((0, 1, 4, 5, 8, 9, 16, 17, 33, 0), dtype=torch.int32)
    offsets_cpu = torch.cat((degrees.new_zeros(1), degrees.cumsum(0, dtype=torch.int32)))
    offsets = offsets_cpu.cuda()
    cols = torch.cat([torch.arange(n, dtype=torch.int32) for n in degrees.tolist()]).cuda()
    rows = torch.arange(len(degrees), dtype=torch.int32).repeat_interleave(degrees).cuda()
    plan = make_row_buckets(offsets_cpu).to("cuda")
    assert torch.equal(plan.row_ids.sort().values.cpu(), torch.nonzero(degrees, as_tuple=True)[0].int())
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        a, b = (torch.randn((n, 73), device="cuda", dtype=dtype) for n in (len(degrees), 33))
        for options in ({}, {"one_tile": True}, {"single_launch": True}):
            run = lambda: sampled_csr_softmax_bucketed(a, b, offsets, cols, plan, **options)
            run()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = run()
            a.mul_(0.75)
            actual.fill_(float("nan"))
            graph.replay()
            expected = expected_probabilities(a, b, rows, cols, degrees.cuda())
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        empty = make_row_buckets(torch.zeros(2, dtype=torch.int32)).to("cuda")
        assert sampled_csr_softmax_bucketed(a[:1], b, torch.zeros_like(offsets[:2]), cols[:0], empty).numel() == 0
        print(dtype, "bucket and active replay, empty rows and odd feature width passed", flush=True)


def check_dispatch_limits():
    for lengths in ((4,), (0, 1, 1024)):
        degrees = torch.tensor(lengths, dtype=torch.int32)
        offsets_cpu = torch.cat((degrees.new_zeros(1), degrees.cumsum(0, dtype=torch.int32)))
        offsets = offsets_cpu.cuda()
        cols = torch.cat([torch.arange(n, dtype=torch.int32) for n in lengths]).cuda()
        a, b = (torch.randn((n, 17), device="cuda", dtype=torch.bfloat16) for n in (len(lengths), 1024))
        plan = make_row_buckets(offsets_cpu).to("cuda")
        actual = sampled_csr_softmax_bucketed(a, b, offsets, cols, plan, single_launch=True)
        expected = sampled_csr_softmax_bucketed(a, b, offsets, cols, plan)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
    print("Single occupied band and 1024-edge mixed bands passed", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--profile", choices=(*METHODS, *BUCKET_METHODS))
    parser.add_argument("--bucket-sweep", action="store_true")
    args = parser.parse_args()
    bucket_sweep = args.bucket_sweep or args.profile in BUCKET_METHODS
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(1162 + args.phase)
    if args.matrix:
        offsets, cols, _, (m, n) = load_matrix(args.matrix)
    else:
        m = n = 4096
        mask = synthetic(m, 531 + args.phase, varying_density=True)
        offsets, cols = torch.from_numpy(mask.indptr).int(), torch.from_numpy(mask.indices).int()
    degrees = offsets.diff()
    rows = torch.arange(m, dtype=torch.int32).repeat_interleave(degrees).cuda()
    maximum = degrees.max().item() if degrees.numel() else 0
    if maximum > 512:
        parser.error("This K=64 fusion benchmark supports row degrees up to 512")
    buckets = None
    bucket_prepare_us = 0
    if bucket_sweep:
        torch.cuda.synchronize()
        started = perf_counter()
        buckets = make_row_buckets(offsets).to("cuda")
        torch.cuda.synchronize()
        bucket_prepare_us = (perf_counter() - started) * 1e6
    offsets, cols, degrees = offsets.cuda(), cols.cuda(), degrees.cuda()
    a, b = (torch.randn((count, 64), dtype=torch.bfloat16, device="cuda") for count in (m, n))
    scale = a.shape[1]**-0.5
    methods = {
        "edge-then-softmax": lambda: csr_row_softmax(
            sampled_dot(a, b, rows, cols, edges_per_program=32, num_warps=2), offsets, maximum, scale=scale),
        "csr-then-softmax": lambda: csr_row_softmax(
            sampled_dot_csr(a, b, offsets, cols, num_warps=2), offsets, maximum, scale=scale),
        "fused": lambda: sampled_csr_softmax(a, b, offsets, cols, maximum),
    }
    if bucket_sweep:
        methods.update({
            "active": lambda: sampled_csr_softmax_bucketed(a, b, offsets, cols, buckets, one_tile=True),
            "bucketed": lambda: sampled_csr_softmax_bucketed(a, b, offsets, cols, buckets),
            "dispatch": lambda: sampled_csr_softmax_bucketed(a, b, offsets, cols, buckets, single_launch=True),
        })
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                dtype="bfloat16", width=a.shape[1], rows=m, columns=n, nnz=cols.numel(), max_degree=maximum,
                phase=args.phase, matrix=args.matrix.name if args.matrix else "mixed-density",
                profile=args.profile,
                bands=buckets.bands if bucket_sweep else (),
                active_rows=buckets.row_ids.numel() if bucket_sweep else None,
                row_plan_bytes=buckets.row_ids.numel() * buckets.row_ids.element_size() if bucket_sweep else 0,
                bucket_prepare_us=bucket_prepare_us,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    expected = expected_probabilities(a, b, rows, cols, degrees)
    with (args.out / "quality.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("method", "max_abs", "peak_tensor_bytes"))
        for name, run in methods.items():
            output = run()
            torch.testing.assert_close(output, expected, atol=2e-6, rtol=2e-5)
            max_abs = (output - expected).abs().max().item() if output.numel() else 0
            del output
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            output = run()
            torch.cuda.synchronize()
            writer.writerow((name, max_abs, torch.cuda.max_memory_allocated() - before))
            del output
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
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = tuple(methods)
    with (args.out / "latency.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("method", "clock", "repeat", "us"))
        for clock in ("graph-gpu", "eager-wall"):
            for repeat in range(2 * len(names)):
                pivot = (args.phase + repeat) % len(names)
                for name in names[pivot:] + names[:pivot]:
                    run = graphs[name].replay if clock == "graph-gpu" else methods[name]
                    writer.writerow((name, clock, repeat + 1, round(sample(run, clock, 12, start, end), 4)))
    print(meta["matrix"], meta["nnz"], "passed", flush=True)


if __name__ == "__main__":
    main()
