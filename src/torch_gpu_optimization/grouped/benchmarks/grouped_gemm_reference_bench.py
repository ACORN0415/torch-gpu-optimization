"""Packed-input timing for the sync-free grouped GEMM prototype (GPU required).

    python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_reference_bench

Per case it reports, as median [p25, p75] us over REPEATS batches of CUDA events:
  eager       per-expert a[s:e] @ b[e] from host offsets (host offsets given; no D2H)
  grouped_mm  torch.nn.functional.grouped_mm with GPU offs (SM86 fallback: D2H copy)
  direct      slot-search Triton kernel, offsets read on GPU
  mapped      GPU tile-map build + mapped kernel (one call, sync-free)
  mapped_pre  mapped kernel with the GPU map prebuilt (isolates lookup vs build)
  map_build   the map-build kernel alone
  static_cpu  mapped kernel with a CPU-built map uploaded once (static-routing control)
  direct_graph / mapped_graph  the same sync-free calls replayed from a CUDA Graph
First-call (JIT compile) time is reported separately and excluded from medians.
--cold rotates through enough input copies to exceed the 5 MiB L2 of an RTX 3080.
Peak memory is torch.cuda.max_memory_allocated above the inputs baseline.
"""
import argparse
import csv
import statistics
import time

import torch

from torch_gpu_optimization.grouped.reference.grouped_gemm import (DEFAULT_CONFIG, build_tile_map, build_tile_map_cpu,  # noqa: E402
                          grouped_gemm_direct, grouped_gemm_mapped)

try:
    from torch.nn.functional import grouped_mm
except ImportError:  # pragma: no cover
    grouped_mm = None

REPEATS, ITERS, WARMUP = 7, 20, 3
L2_BYTES = 5 * 1024 * 1024


def lengths_for(E, M, routing, g):
    if routing == "balanced":
        w = torch.ones(E)
    elif routing == "skewed":  # roughly Zipf
        w = 1.0 / torch.arange(1, E + 1, dtype=torch.float)
    else:  # "empty": a quarter of experts get nothing
        w = torch.rand(E, generator=g) * (torch.arange(E) % 4 != 0)
    return torch.multinomial(w, M, replacement=True, generator=g).bincount(minlength=E).tolist()


def time_fn(fn):
    """Return (first_call_s, [per-call us per repeat])."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn(0)
    torch.cuda.synchronize()
    first = time.perf_counter() - t0
    for i in range(WARMUP):
        fn(i)
    samples = []
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(REPEATS):
        torch.cuda.synchronize()
        start.record()
        for i in range(ITERS):
            fn(i)
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000 / ITERS)
    return first, samples


def summarize(samples):
    q = statistics.quantiles(samples, n=4)
    return statistics.median(samples), q[0], q[2]


def peak_above(fn, baseline):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    fn(0)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - baseline


def capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(0)
    torch.cuda.current_stream().wait_stream(s)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(0)
    return lambda i: graph.replay()


def run_case(E, M, K, N, routing, cold, g, dtype=torch.float16):
    lengths = lengths_for(E, M, routing, g)
    ends = torch.tensor(lengths).cumsum(0).tolist()
    bytes_per_set = (M * K + E * K * N + M * N) * 2
    copies = max(1, -(-3 * L2_BYTES // bytes_per_set)) if cold else 1
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    a_set = [torch.randn(M, K, device="cuda", dtype=dtype) * K ** -0.25 for _ in range(copies)]
    b_set = [(torch.randn(E, N, K, device="cuda", dtype=dtype) * K ** -0.25).transpose(-1, -2)
             for _ in range(copies)]
    offs = torch.tensor(ends, dtype=torch.int32, device="cuda")
    outs = [torch.empty(M, N, device="cuda", dtype=dtype) for _ in range(copies)]
    block_m = DEFAULT_CONFIG["BLOCK_M"]
    gpu_map = build_tile_map(offs, M, block_m)
    cpu_map = tuple(t.cuda() for t in build_tile_map_cpu(ends, M, block_m))
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    pick = lambda i: (a_set[i % copies], b_set[i % copies], outs[i % copies])  # noqa: E731

    def eager(i):
        a, b, o = pick(i)
        start = 0
        for e, end in enumerate(ends):
            if end > start:
                torch.mm(a[start:end], b[e], out=o[start:end])
            start = end

    methods = {"eager": eager}
    if grouped_mm is not None:
        methods["grouped_mm"] = lambda i: grouped_mm(pick(i)[0], pick(i)[1], offs=offs)
    methods.update({
        "direct": lambda i: grouped_gemm_direct(*pick(i)[:2], offs, out=pick(i)[2]),
        "mapped": lambda i: grouped_gemm_mapped(*pick(i)[:2], offs, out=pick(i)[2]),
        "mapped_pre": lambda i: grouped_gemm_mapped(*pick(i)[:2], offs, tile_map=gpu_map, out=pick(i)[2]),
        "map_build": lambda i: build_tile_map(offs, M, block_m, out=gpu_map),
        "static_cpu": lambda i: grouped_gemm_mapped(*pick(i)[:2], offs, tile_map=cpu_map, out=pick(i)[2]),
    })
    # correctness gate against eager before timing
    eager(0)
    expect = outs[0].clone()
    for name in ("direct", "mapped", "mapped_pre", "static_cpu"):
        outs[0].fill_(0)
        methods[name](0)
        torch.testing.assert_close(outs[0][:ends[-1]], expect[:ends[-1]], atol=1e-2, rtol=1e-2)
    rows = []
    for name, fn in methods.items():
        first, samples = time_fn(fn)
        med, p25, p75 = summarize(samples)
        rows.append(dict(method=name, median_us=med, p25_us=p25, p75_us=p75,
                         first_call_ms=first * 1e3, peak_extra_bytes=peak_above(fn, baseline)))
    for name in ("direct", "mapped"):
        try:
            replay = capture(methods[name])
        except RuntimeError as error:
            rows.append(dict(method=name + "_graph", error=str(error).splitlines()[0]))
            continue
        _, samples = time_fn(replay)
        med, p25, p75 = summarize(samples)
        rows.append(dict(method=name + "_graph", median_us=med, p25_us=p25, p75_us=p75))
    slots = E + M // block_m
    real_tiles = sum(-(-n // block_m) for n in lengths)
    for row in rows:
        row.update(E=E, M=M, K=K, N=N, routing=routing, cold=cold, copies=copies,
                   row_slots=slots, real_row_tiles=real_tiles, empty_experts=lengths.count(0))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--cold", action="store_true")
    p.add_argument("--csv", default="grouped-gemm-bench.csv")
    args = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    import triton
    print(torch.__version__, triton.__version__, torch.cuda.get_device_name(),
          torch.cuda.get_device_capability(), DEFAULT_CONFIG, flush=True)
    g = torch.Generator().manual_seed(20261204)
    shapes = [(1024, 1408)] if args.quick else [(1024, 1408), (2048, 768), (1000, 1416)]
    experts = (8, 64) if args.quick else (8, 16, 32, 64)
    tokens = (128, 4096) if args.quick else (64, 512, 4096, 16384)
    routings = ("balanced", "skewed") if args.quick else ("balanced", "skewed", "empty")
    all_rows = []
    for K, N in shapes:
        for E in experts:
            for M in tokens:
                for routing in routings:
                    rows = run_case(E, M, K, N, routing, args.cold, g)
                    all_rows += rows
                    line = " ".join(f"{r['method']}={r.get('median_us', float('nan')):.1f}" for r in rows)
                    print(f"K={K} N={N} E={E} M={M} {routing}: {line}", flush=True)
    keys = sorted({k for r in all_rows for k in r})
    with open(args.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(all_rows)
    print("wrote", args.csv)


if __name__ == "__main__":
    main()
