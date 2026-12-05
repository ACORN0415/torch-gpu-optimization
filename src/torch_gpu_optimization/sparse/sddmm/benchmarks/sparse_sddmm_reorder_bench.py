"""Benchmark bipartite RCM tile scheduling for static CSR SDDMM."""

import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import triton
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import compact_columns, make_compact_rows, pack_columns_17, sampled_dot, sampled_dot_compact, sampled_dot_csr
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.spmm.sparse_spmm import make_segment_plan
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


DENSITIES = {f"{mode}-{minimum}": (mode, minimum)
             for mode in ("natural", "rcm") for minimum in (8, 16, 32, 64)}
TAIL_PAIRS = ("natural-64", "rcm-16", "rcm-64")
TAIL_METHODS = {f"{name}-csr": DENSITIES[name] for name in TAIL_PAIRS}
SIMT_TILES = {f"edge{e}-w{w}": (e, w)
              for e in (4, 8, 16, 32) for w in (1, 2, 4) if (e, w) != (8, 4)}

COMPACT_COLUMNS = "compact32-columns"
BITPLAN_COLUMNS = "compact32-bitplane"
COMPACT_TILES = {"compact8-w4": (8, 4), "compact32-w2": (32, 2)}
CSR_TILES = {f"csr-{kind}-w{w}": (kind, w) for kind in ("row", "plan") for w in (1, 2, 4)}


def synthetic(n, seed, *, varying_density=False):
    rng = torch.Generator().manual_seed(seed)
    rows = torch.randperm(n, generator=rng).repeat_interleave(16)
    cols = torch.randperm(n, generator=rng).reshape(-1, 1, 16).expand(-1, 16, -1).reshape(-1)
    if varying_density:
        lanes = torch.arange(16)
        degrees = torch.tensor((2, 4, 8, 16))[torch.arange(n // 16) % 4]
        keep = ((lanes[None, :] - lanes[:, None]).remainder(16)[None, :, :]
                < degrees[:, None, None]).flatten()
        rows, cols = rows[keep], cols[keep]
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows.numpy(), cols.numpy())), shape=(n, n))


def orders(matrix):
    graph = sparse.bmat([[None, matrix], [matrix.T, None]], format="csr")
    walk = reverse_cuthill_mckee(graph, symmetric_mode=True)
    m, _ = matrix.shape
    return torch.from_numpy(walk[walk < m].copy()).int(), torch.from_numpy((walk[walk >= m] - m).copy()).int()


def reference(a, b, rows, cols):
    return torch.cat([(a[r].double() * b[c].double()).sum(dim=-1).float()
                      for r, c in zip(rows.split(16384), cols.split(16384))])


def check_edges():
    m, n = 19, 21
    row_order = torch.arange(m - 1, -1, -1, dtype=torch.int32)
    col_order = torch.roll(torch.arange(n, dtype=torch.int32), 2)
    coordinate_rows = [0, 0, 2, 2] + [r for r in range(16, m) for _ in range(16, n)]
    coordinate_cols = [0, 17, 0, 17] + [c for _ in range(16, m) for c in range(16, n)]
    matrix = sparse.csr_matrix(
        (np.ones(len(coordinate_rows)), (row_order[coordinate_rows], col_order[coordinate_cols])),
        shape=(m, n),
    )
    offsets, cols = torch.from_numpy(matrix.indptr).int(), torch.from_numpy(matrix.indices).int()
    plans = tuple(make_hybrid_plan(offsets, cols, (m, n), minimum=4, row_order=row_order,
                                   col_order=col_order, tail_order=tail_order).to("cuda")
                  for tail_order in ("tile", "csr"))
    tile, csr = plans
    assert tile.blocks.shape[0] == 1 and tile.tail_rows.numel() == 4
    assert torch.equal(tile.mapping, csr.mapping)
    assert torch.equal(tile.destinations.sort().values, csr.destinations)
    assert not torch.equal(tile.destinations, csr.destinations)
    rows = torch.arange(m, dtype=torch.int32).repeat_interleave(offsets.diff()).cuda()
    a, b = (torch.randn((size, 73), device="cuda", dtype=torch.float16) for size in (m, n))
    torch.testing.assert_close(sampled_dot_hybrid(a, b, tile).view(torch.int32),
                               sampled_dot_hybrid(a, b, csr).view(torch.int32), atol=0, rtol=0)
    for plan in plans:
        sampled_dot_hybrid(a, b, plan)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = sampled_dot_hybrid(a, b, plan)
        a.mul_(0.5)
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, reference(a, b, rows, cols.cuda()), atol=2e-5, rtol=2e-5)


def check_simt_edges():
    rows = torch.arange(37, device="cuda", dtype=torch.int32).remainder(9)
    cols = torch.arange(37, device="cuda", dtype=torch.int32).remainder(11)
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for width in (1, 73, 1024):
            a, b = (torch.randn((n, width), device="cuda", dtype=dtype) for n in (9, 11))
            expected = reference(a, b, rows, cols)
            for edges, warps in ((4, 1), (32, 1), (32, 2), (32, 4)):
                result = sampled_dot(a, b, rows, cols, edges_per_program=edges, num_warps=warps)
                torch.testing.assert_close(result, expected, atol=5e-5, rtol=2e-5)
    print("SIMT extremes passed for FP16, BF16 and FP32 at widths 1, 73 and 1024", flush=True)


def check_csr_edges():
    degrees = torch.tensor((0, 1, 16, 17, 32, 35, 0), dtype=torch.int32)
    offsets_cpu = torch.cat((degrees.new_zeros(1), degrees.cumsum(0, dtype=torch.int32)))
    offsets = offsets_cpu.cuda()
    rows = torch.arange(len(degrees), dtype=torch.int32).repeat_interleave(degrees).cuda()
    cols = torch.cat([torch.arange(count, dtype=torch.int32) for count in degrees.tolist()]).cuda()
    plans = (None, make_segment_plan(offsets_cpu, 16).cuda(),
             make_segment_plan(offsets_cpu, 16, long_rows_only=True).cuda())
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        a = torch.randn((len(degrees), 73), device="cuda", dtype=dtype)
        b = torch.randn((35, 73), device="cuda", dtype=dtype)
        for plan in plans:
            for warps in (1, 2, 4):
                actual = sampled_dot_csr(a, b, offsets, cols, plan=plan, num_warps=warps)
                assert actual.dtype == torch.float32
                torch.testing.assert_close(actual, reference(a, b, rows, cols), atol=2e-5, rtol=2e-5)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = sampled_dot_csr(a, b, offsets, cols, plan=plan, num_warps=2)
            a.mul_(0.5)
            actual.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(actual, reference(a, b, rows, cols), atol=2e-5, rtol=2e-5)
        assert sampled_dot_csr(a[:0], b, offsets[:1], cols[:0]).shape == (0,)
        print(dtype, "CSR empty rows, segments, odd width and replay passed", flush=True)


def check_compact_edges():
    for gap, encoding in ((255, torch.uint8), (256, torch.uint16), (32768, torch.uint16),
                          (65535, torch.uint16), (65536, torch.int32)):
        counts = torch.zeros(gap + 1, dtype=torch.int32)
        counts[0], counts[-1] = 2, 3
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
        plan = make_compact_rows(offsets, edges_per_program=4).to("cuda")
        assert plan.rows.dtype == encoding
        a = torch.randn((gap + 1, 7), device="cuda", dtype=torch.float16)
        b = torch.randn((3, 7), device="cuda", dtype=a.dtype)
        rows = torch.tensor([0, 0, gap, gap, gap], device="cuda", dtype=torch.int32)
        cols = torch.tensor([0, 1, 0, 1, 2], device="cuda", dtype=torch.int32)
        sampled_dot_compact(a, b, plan, cols)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = sampled_dot_compact(a, b, plan, cols)
        a.mul_(0.5)
        actual.fill_(float("nan"))
        graph.replay()
        expected = sampled_dot(a, b, rows, cols, edges_per_program=4, num_warps=2)
        torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)
        print("gap", gap, "encoding", encoding, "bitwise replay passed", flush=True)
    empty = make_compact_rows(torch.zeros(4, dtype=torch.int32)).to("cuda")
    assert sampled_dot_compact(a[:3], b, empty, cols[:0]).shape == (0,)


def check_compact_columns():
    offsets = torch.tensor((0, 2, 5), dtype=torch.int32)
    plan = make_compact_rows(offsets, edges_per_program=4).to("cuda")
    for limit, dtype in ((255, torch.uint8), (256, torch.uint16), (32768, torch.uint16),
                         (65535, torch.uint16), (65536, torch.int32)):
        raw = torch.tensor((0, limit, limit, 0, 1), dtype=torch.int32)
        packed = compact_columns(raw, limit + 1).cuda()
        assert packed.dtype == dtype
        original = raw.cuda()
        a = torch.randn((2, 7), device="cuda", dtype=torch.float16)
        b = torch.randn((limit + 1, 7), device="cuda", dtype=a.dtype)
        sampled_dot_compact(a, b, plan, packed)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = sampled_dot_compact(a, b, plan, packed)
        b.mul_(0.5)
        actual.fill_(float("nan"))
        graph.replay()
        expected = sampled_dot_compact(a, b, plan, original)
        torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)
        print("maximum column", limit, dtype, "bitwise replay passed", flush=True)
    empty = compact_columns(torch.empty(0, dtype=torch.int32), 0)
    assert empty.numel() == 0
    for invalid in (-1, 5):
        try:
            compact_columns(torch.tensor([invalid], dtype=torch.int32), 5)
        except ValueError:
            continue
        raise AssertionError("Accepted out-of-range SDDMM column ID")


def check_column_bitplane():
    offsets = torch.tensor((0, 17, 33, 69), dtype=torch.int32)
    for maximum in (65535, 65536, 131071, 131072):
        raw = (torch.arange(69, dtype=torch.int32) * 2189).remainder(maximum + 1)
        raw[31], raw[63], raw[68] = maximum, maximum, maximum
        low, high = pack_columns_17(raw, maximum + 1)
        assert (high is not None) == (65536 <= maximum <= 131071)
        reconstructed = low.to(torch.int64)
        if high is not None:
            assert high[0] < 0 and high[1] < 0
            where = torch.arange(raw.numel())
            reconstructed += ((high[where // 32].to(torch.int64) >> (where % 32)) & 1) << 16
        assert torch.equal(reconstructed, raw.to(torch.int64))
        a = torch.randn((3, 7), device="cuda", dtype=torch.bfloat16)
        b = torch.randn((maximum + 1, 7), device="cuda", dtype=a.dtype)
        raw_gpu, low_gpu = raw.cuda(), low.cuda()
        high_gpu = high.cuda() if high is not None else None
        for edges in (4, 8, 16, 32):
            plan = make_compact_rows(offsets, edges_per_program=edges).to("cuda")
            sampled_dot_compact(a, b, plan, low_gpu, column_high_bits=high_gpu)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                result = sampled_dot_compact(a, b, plan, low_gpu, column_high_bits=high_gpu)
            a.mul_(0.5)
            result.fill_(float("nan"))
            graph.replay()
            expected = sampled_dot_compact(a, b, plan, raw_gpu)
            torch.testing.assert_close(result.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)
        print("maximum column", maximum, "low dtype", low.dtype, "bitmask", high is not None,
              "all four tile sizes passed exact replay", flush=True)
    empty, high = pack_columns_17(torch.empty(0, dtype=torch.int32), 0)
    assert empty.numel() == 0 and high is None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=("edge", "natural", "rcm", *DENSITIES, *TAIL_METHODS, *SIMT_TILES, *CSR_TILES, *COMPACT_TILES, COMPACT_COLUMNS, BITPLAN_COLUMNS))
    parser.add_argument("--density-sweep", action="store_true")
    parser.add_argument("--tail-sweep", action="store_true")
    parser.add_argument("--simt-sweep", action="store_true")
    parser.add_argument("--csr-sweep", action="store_true")
    parser.add_argument("--compact-sweep", action="store_true")
    parser.add_argument("--column-sweep", action="store_true")
    parser.add_argument("--column-bit-sweep", action="store_true")
    args = parser.parse_args()
    bit_sweep = args.column_bit_sweep or args.profile == BITPLAN_COLUMNS
    column_sweep = args.column_sweep or bit_sweep or args.profile == COMPACT_COLUMNS
    if column_sweep and args.profile not in (None, "edge", "edge32-w2", "compact32-w2", COMPACT_COLUMNS, BITPLAN_COLUMNS):
        parser.error("The column sweep supports 32-edge compact and direct edge controls")
    compact_sweep = args.compact_sweep or column_sweep or args.profile in COMPACT_TILES
    if compact_sweep and (args.simt_sweep or args.csr_sweep or args.density_sweep or args.tail_sweep
                          or args.profile not in (None, "edge", "edge32-w2", *COMPACT_TILES, COMPACT_COLUMNS, BITPLAN_COLUMNS)):
        parser.error("The compact sweep supports only compact and direct edge controls")
    csr_sweep = args.csr_sweep or args.profile in CSR_TILES
    if csr_sweep and (args.simt_sweep or args.density_sweep or args.tail_sweep
                      or args.profile not in (None, "edge", "edge32-w2", *CSR_TILES)):
        parser.error("The CSR sweep supports only CSR and direct edge controls")
    simt_sweep = args.simt_sweep or args.profile in SIMT_TILES
    if simt_sweep and not (csr_sweep or compact_sweep) and (args.density_sweep or args.tail_sweep
                       or args.profile not in (None, "edge", *SIMT_TILES)):
        parser.error("The SIMT sweep requires a direct edge profile and cannot be combined with hybrid sweeps")
    sweep = args.density_sweep or args.profile in DENSITIES
    tail_sweep = args.tail_sweep or args.profile in TAIL_METHODS
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(1207 + args.phase)
    check_edges()
    if args.matrix:
        offsets, cols, _, shape = load_matrix(args.matrix)
        m, n = shape
        matrix = sparse.csr_matrix((np.ones(len(cols), dtype=np.int8), cols.numpy(), offsets.numpy()), shape=shape)
        digest = hashlib.sha256()
        with args.matrix.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        fingerprint = digest.hexdigest()
    else:
        m = n = 4096
        matrix = synthetic(m, 500 + args.phase, varying_density=sweep or tail_sweep or simt_sweep or csr_sweep or compact_sweep)
        offsets, cols = torch.from_numpy(matrix.indptr).int(), torch.from_numpy(matrix.indices).int()
        fingerprint = None
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               phase=args.phase, profile=args.profile, rows=m, columns=n, nnz=len(cols),
               matrix=args.matrix.name if args.matrix else "shuffled-blocks", sha256=fingerprint, density_sweep=sweep, tail_sweep=tail_sweep, simt_sweep=simt_sweep, csr_sweep=csr_sweep, compact_sweep=compact_sweep, column_sweep=column_sweep, bit_sweep=bit_sweep,
               commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    rows = torch.arange(m, dtype=torch.int32).repeat_interleave(offsets.diff()).cuda()
    cols_gpu = cols.cuda()
    configs = {"natural": ("natural", 128), "rcm": ("rcm", 128)}
    if sweep:
        configs.update(DENSITIES)
    if tail_sweep:
        configs.update({name: DENSITIES[name] for name in TAIL_PAIRS})
        configs.update(TAIL_METHODS)
    if simt_sweep or csr_sweep or compact_sweep:
        configs = {}
    if args.profile:
        configs = {name: config for name, config in configs.items() if name == args.profile}
    row_order = col_order = None
    rcm_order_us = 0
    if any(mode == "rcm" for mode, _ in configs.values()):
        start = perf_counter()
        row_order, col_order = orders(matrix)
        rcm_order_us = (perf_counter() - start) * 1e6
    a, b = (torch.randn((count, 128), dtype=torch.bfloat16, device="cuda") for count in (m, n))
    expected = reference(a, b, rows, cols_gpu)
    methods = {"edge": lambda: sampled_dot(a, b, rows, cols_gpu)}
    if simt_sweep or csr_sweep or compact_sweep:
        edge_tiles = {"edge32-w2": (32, 2)} if csr_sweep or compact_sweep else SIMT_TILES
        for label, (edges, warps) in edge_tiles.items():
            if not args.profile or args.profile == label:
                methods[label] = lambda e=edges, w=warps: sampled_dot(a, b, rows, cols_gpu,
                                                                     edges_per_program=e, num_warps=w)
    plans = {}
    for name, (mode, minimum) in configs.items():
        permuted = mode == "rcm"
        torch.cuda.synchronize()
        start = perf_counter()
        plan = make_hybrid_plan(offsets, cols, (m, n), minimum=minimum,
                                row_order=row_order if permuted else None,
                                col_order=col_order if permuted else None,
                                tail_order="csr" if name in TAIL_METHODS else "tile").to("cuda")
        torch.cuda.synchronize()
        prepare = (perf_counter() - start) * 1e6
        plans[name] = (plan, prepare + (rcm_order_us if permuted else 0))
        methods[name] = lambda plan=plan: sampled_dot_hybrid(a, b, plan)
    csr_metadata = {}
    if csr_sweep:
        offsets_gpu = offsets.cuda()
        selected = {name: config for name, config in CSR_TILES.items() if not args.profile or name == args.profile}
        segments = None
        segment_us = 0
        if any(kind == "plan" for kind, _ in selected.values()):
            torch.cuda.synchronize()
            start = perf_counter()
            segments = make_segment_plan(offsets, 16).cuda()
            torch.cuda.synchronize()
            segment_us = (perf_counter() - start) * 1e6
        for label, (kind, warps) in selected.items():
            metadata = segments if kind == "plan" else None
            methods[label] = lambda p=metadata, w=warps: sampled_dot_csr(
                a, b, offsets_gpu, cols_gpu, plan=p, num_warps=w)
            csr_metadata[label] = (metadata.numel() * metadata.element_size(), segment_us) if metadata is not None else (0, 0)
    column_metadata = {}
    if compact_sweep:
        for name, (edges, warps) in COMPACT_TILES.items():
            if column_sweep and edges != 32:
                continue
            if args.profile and args.profile not in (name, COMPACT_COLUMNS, BITPLAN_COLUMNS):
                continue
            torch.cuda.synchronize()
            start = perf_counter()
            packed = make_compact_rows(offsets, edges_per_program=edges).to("cuda")
            torch.cuda.synchronize()
            csr_metadata[name] = (packed.nbytes, (perf_counter() - start) * 1e6)
            methods[name] = lambda p=packed, w=warps: sampled_dot_compact(a, b, p, cols_gpu, num_warps=w)
            column_variants = {COMPACT_COLUMNS: False} if column_sweep else {}
            if bit_sweep:
                column_variants[BITPLAN_COLUMNS] = True
            for label, use_bitplane in column_variants.items():
                if args.profile not in (None, label):
                    continue
                start = perf_counter()
                if use_bitplane:
                    compact, high = pack_columns_17(cols, n)
                else:
                    compact, high = compact_columns(cols, n), None
                packed_cols = cols_gpu if compact.dtype == cols.dtype else compact.cuda()
                packed_high = high.cuda() if high is not None else None
                torch.cuda.synchronize()
                columns_prepare = (perf_counter() - start) * 1e6
                col_bytes = packed_cols.numel() * packed_cols.element_size()
                encoding = str(packed_cols.dtype).removeprefix("torch.")
                if packed_high is not None:
                    col_bytes += packed_high.numel() * packed_high.element_size()
                    encoding = "uint16+bitmask"
                csr_metadata[label] = (packed.nbytes, csr_metadata[name][1] + columns_prepare)
                column_metadata[label] = (col_bytes, encoding, columns_prepare)
                methods[label] = lambda p=packed, w=warps, c=packed_cols, high=packed_high: sampled_dot_compact(
                    a, b, p, c, num_warps=w, column_high_bits=high)
    with (args.out / "plan.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("method", "tiles", "tail_nnz", "plan_bytes", "prepare_us", "max_abs", "column_bytes", "column_dtype", "column_prepare_us"))
        for name, run in methods.items():
            actual = run()
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            plan, prepare = plans.get(name, (None, 0))
            if name in csr_metadata:
                metadata_bytes, prepare = csr_metadata[name]
                stats = (0, len(cols), metadata_bytes)
            else:
                stats = ((plan.blocks.shape[0], plan.tail_rows.numel(), plan.nbytes)
                         if plan is not None else (0, len(cols), rows.numel() * 4))
            max_abs = (actual - expected).abs().max().item() if actual.numel() else 0
            col_stats = column_metadata.get(name, (cols_gpu.numel() * cols_gpu.element_size(), "int32", 0))
            writer.writerow((name, *stats, round(prepare, 2), max_abs, *col_stats))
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
    x, y = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = tuple(methods)
    with (args.out / "latency.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("method", "clock", "repeat", "us"))
        for clock in ("graph-gpu", "eager-wall"):
            for repeat in range(2 * len(names)):
                pivot = (args.phase + repeat) % len(names)
                for name in names[pivot:] + names[:pivot]:
                    run = graphs[name].replay if clock == "graph-gpu" else methods[name]
                    writer.writerow((name, clock, repeat + 1, round(sample(run, clock, 12, x, y), 4)))
    print(env["matrix"], len(cols), "passed", flush=True)


if __name__ == "__main__":
    main()
