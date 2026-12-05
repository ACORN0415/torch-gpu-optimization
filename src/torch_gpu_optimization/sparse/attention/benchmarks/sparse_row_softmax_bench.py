"""Compare fused SDDMM and row softmax against two materialized paths."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import csr_row_softmax, make_row_buckets, sampled_csr_softmax, sampled_csr_softmax_bucketed
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import make_attention_edge_slots, sampled_csr_attention
from torch_gpu_optimization.sparse.spmm.sparse_spmm import csr_spmm
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan, sampled_csr_attention_hybrid
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import sampled_dot, sampled_dot_csr
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference, synthetic
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix

METHODS = ("edge-then-softmax", "csr-then-softmax", "fused")
MERGE_METHODS = {f"merge-w{warps}": warps for warps in (1, 2, 4)}
WORKSPACE_METHODS = ("interleaved-workspace", "aligned-workspace")
OUTPUT_METHODS = ("direct-bf16-output", "cast-bf16-output")
WINDOW_METHOD = "hybrid-window-attention"
WINDOW_ZERO_CONTROL = "hybrid-window-full-zero"
WINDOW_SIMT_W4 = "window-simt-control-w4"
WINDOW_LAUNCH_METHODS = ("hybrid-window-one-w4", "hybrid-window-two-w4", "hybrid-window-one-w2")
WINDOW_OUTPUT_METHODS = (WINDOW_METHOD, "hybrid-window-one-w2")
WINDOW_QK_TILES = {f"hybrid-window-qk{tile}": tile for tile in (16, 32, 64)}
ATTENTION_METHODS = (WINDOW_METHOD, WINDOW_ZERO_CONTROL, WINDOW_SIMT_W4, *WINDOW_LAUNCH_METHODS, "window-simt-control", "dispatch-spmm", "dispatch-active-spmm", "fused-attention", "fused-attention-fill")
BUCKET_METHODS = ("active", "bucketed", "dispatch")


ATTENTION_TILES = {f"attention-w{warps}-v{tile}": (warps, tile)
                   for warps in (1, 2, 4) for tile in (16, 32, 64)}


ATTENTION_SPLITS = {
    "attention-split16": (16, 1, 64),
    "attention-split32": (32, 1, 64),
    "attention-split64-v16": (64, 1, 16),
}


ATTENTION_PACKS = {
    "attention-pack2-v64": (2, 4, 64, 16),
    "attention-pack4-v64": (4, 4, 64, 16),
    "attention-pack4-w2-v64": (4, 2, 64, 16),
    "attention-pack4-v16": (4, 4, 16, 16),
}


ATTENTION_PACK_LIMITS = {
    f"attention-pack4-w{warps}-v{tile}-d{degree}": (4, warps, tile, degree)
    for warps, tile in ((2, 64), (4, 16)) for degree in (4, 8, 32, 64)
}


ATTENTION_QK_TILES = {
    f"attention-qk{k}-w{warps}-v{tile}-d{degree}": (k, warps, tile, degree)
    for warps, tile, degree in ((2, 64, 32), (2, 64, 64), (4, 16, 64))
    for k in (16, 32, 64)
}


ATTENTION_ONLINE = {
    f"attention-online{edges}-qk{k}": (edges, k)
    for edges in (32, 64, 128) for k in (16, 32)
}


ATTENTION_PARALLEL = {
    **{f"attention-parallel{edges}-qk32": (edges, edges) for edges in (32, 64, 128)},
    **{f"attention-parallel{edges}-above{cutoff}": (edges, cutoff)
       for edges in (32, 64) for cutoff in (64, 128, 256) if cutoff > edges},
}


ATTENTION_COMPACT = {
    "attention-compact32-above128": (32, 128),
    "attention-compact64-above256": (64, 256),
}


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


def check_attention(value_dtype=torch.float32):
    for lengths, width, features in (((0, 1, 5, 0), 19, 17), ((0,) * 37, 137, 17),
                                      ((513,), 65, 17), ((513,), 65, 33)):
        offsets_cpu = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
        plan = make_row_buckets(offsets_cpu).to("cuda")
        offsets = offsets_cpu.cuda()
        cols = torch.arange(sum(lengths), device="cuda", dtype=torch.int32) % 7
        a = torch.randn((len(lengths), features), device="cuda", dtype=torch.float16)
        b = torch.randn((7, features), device="cuda", dtype=torch.float16)
        values = torch.randn((7, width), device="cuda", dtype=value_dtype)

        empty_rows = torch.nonzero(offsets_cpu.diff() == 0).flatten().int().cuda()

        def run():
            return sampled_csr_attention(a, b, values, offsets, cols, plan, empty_rows=empty_rows,
                                         num_warps=2, block_v=16, split_degree=4)

        assert sampled_csr_attention(a, b, values[:, :0].contiguous(), offsets, cols, plan).shape == (len(lengths), 0)
        run()
        stream_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(stream_graph):
            out = run()
        b.mul_(0.5)
        values.add_(0.25)
        out.fill_(float("nan"))
        stream_graph.replay()
        rows = torch.arange(len(lengths), device="cuda").repeat_interleave(offsets.diff())
        weights = expected_probabilities(a, b, rows, cols, offsets.diff())
        expected = torch.segment_reduce(weights.double()[:, None] * values[cols].double(),
                                        "sum", lengths=offsets.diff()).float()
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, expected, atol=4e-6, rtol=2e-5)
    print("Attention replay, empty rows, odd widths, wide tiled fusion and fallback passed", flush=True)


def check_attention_packing(value_dtype=torch.float32):
    lengths = (0, 1, 1, 5, 4, 0, 17, 16, 1, 35, 65)
    offsets_cpu = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    plan = make_row_buckets(offsets_cpu).to("cuda")
    offsets = offsets_cpu.cuda()
    cols = (torch.arange(sum(lengths), device="cuda", dtype=torch.int32) % 9).contiguous()
    a = torch.randn((len(lengths), 17), device="cuda", dtype=torch.float16)
    b = torch.randn((9, 17), device="cuda", dtype=torch.float16)
    values = torch.randn((9, 19), device="cuda", dtype=value_dtype)
    empty = torch.tensor((0, 5), device="cuda", dtype=torch.int32)
    for packed, degree in ((2, 4), (4, 16), (4, 32), (4, 64)):
        def run():
            return sampled_csr_attention(a, b, values, offsets, cols, plan, empty_rows=empty,
                                         block_v=16, rows_per_cta=packed, pack_degree=degree, block_qk=16)

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        values.add_(0.25)
        out.fill_(float("nan"))
        graph.replay()
        expected = sampled_csr_attention(a, b, values, offsets, cols, plan)
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, expected, atol=4e-6, rtol=2e-5)
    print("Packed attention replay, partial bands, mixed degree and empty rows passed", flush=True)


def check_online_attention(*, parallel=False, cutoff=None, compact=False, value_dtype=torch.float32):
    lengths = (0, 1, 17, 65, 257, 513, 900, 0) if compact else (0, 1, 17, 65, 513, 0)
    cpu = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cpu_plan = make_row_buckets(cpu)
    plan = cpu_plan.to("cuda")
    slots = make_attention_edge_slots(cpu, cpu_plan, 32, cutoff).to("cuda") if compact else None
    offsets = cpu.cuda()
    columns = torch.arange(sum(lengths), device="cuda", dtype=torch.int32)
    a = torch.randn((len(lengths), 65), device="cuda", dtype=torch.float16) * 3
    b = torch.randn((len(columns), 65), device="cuda", dtype=torch.float16) * 3
    values = torch.randn((len(columns), 67), device="cuda", dtype=value_dtype)
    empty = torch.tensor((0, len(lengths) - 1), device="cuda", dtype=torch.int32)

    def run():
        return sampled_csr_attention(a, b, values, offsets, columns, plan,
                                     empty_rows=empty, rows_per_cta=4, block_qk=16,
                                     block_v=16, online_edges=32, parallel_edges=parallel, split_above=cutoff, edge_slots=slots)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = run()
    b.mul_(0.5)
    values.add_(0.25)
    actual.fill_(float("nan"))
    graph.replay()
    rows = torch.arange(len(lengths), device="cuda").repeat_interleave(offsets.diff())
    weights = expected_probabilities(a, b, rows, columns, offsets.diff())
    expected = torch.segment_reduce(weights.double()[:, None] * values.double(),
                                    "sum", lengths=offsets.diff()).float()
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=5e-6, rtol=2e-5)
    a.zero_()
    values.fill_(2e38)
    graph.replay()
    expected[rows.unique()] = values[0, 0].float()
    torch.testing.assert_close(actual, expected, atol=0, rtol=2e-5)
    print("Online attention replay, partial and empty rows, odd widths and large finite values passed", flush=True)


def check_bf16_parallel_output():
    """Check that BF16 storage does not round the partial softmax maxima."""
    cpu_offsets = torch.tensor([0, 64], dtype=torch.int32)
    cpu_plan = make_row_buckets(cpu_offsets)
    offsets, plan = cpu_offsets.cuda(), cpu_plan.to("cuda")
    query = torch.ones((1, 1), device="cuda")
    key = torch.full((64, 1), 256.0, device="cuda")
    key[32:] = 256.5
    values = torch.zeros((64, 1), dtype=torch.bfloat16, device="cuda")
    values[32:] = 1
    cols = torch.arange(64, dtype=torch.int32, device="cuda")
    compact = make_attention_edge_slots(cpu_offsets, cpu_plan, 32, 32).to("cuda")
    expected = torch.tensor([[0.5]], device="cuda").sigmoid().bfloat16()
    for slots in (None, compact):
        actual = sampled_csr_attention(
            query, key, values, offsets, cols, plan, online_edges=32, parallel_edges=True,
            edge_slots=slots, output_dtype=torch.bfloat16,
        )
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    print("BF16 parallel and compact attention preserve FP32 partial maxima", flush=True)


def check_attention_windows():
    """Check bit 31, a tiled empty row and a trailing SIMT row on replay."""
    lengths = torch.tensor([0] + [32] * 15 + [3], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32)))
    columns = torch.cat((torch.arange(32, dtype=torch.int32).repeat(15), torch.tensor([0, 2, 31], dtype=torch.int32)))
    plan = make_attention_window_plan(offsets, columns, (17, 32)).to("cuda")
    assert plan.starts.numel() == 1 and plan.covered_edges == 480
    q = torch.randn((17, 33), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((32, 33), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((32, 19), dtype=torch.bfloat16, device="cuda")
    sampled_csr_attention_hybrid(q, k, v, plan)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sampled_csr_attention_hybrid(q, k, v, plan)
    v.add_(0.25)
    out.fill_(float("nan"))
    graph.replay()
    cols = columns.cuda()
    degree = lengths.cuda()
    rows = torch.arange(17, device="cuda").repeat_interleave(degree)
    weights = expected_probabilities(q, k, rows, cols, degree)
    expected = torch.segment_reduce(weights.double()[:, None] * v[cols].double(), "sum", lengths=degree).float()
    torch.testing.assert_close(out, expected, atol=4e-5, rtol=2e-5)
    for tile in (16, 32, 64):
        for one_grid in (False, True):
            actual = sampled_csr_attention_hybrid(q, k, v, plan, qk_tile=tile, single_launch=one_grid)
            torch.testing.assert_close(actual, expected, atol=4e-5, rtol=2e-5)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = sampled_csr_attention_hybrid(q, k, v, plan, qk_tile=tile, single_launch=one_grid)
            v.neg_()
            actual.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(actual, -expected, atol=4e-5, rtol=2e-5)
            v.neg_()
    malformed = torch.tensor([0, 2147483647, -2, 1], dtype=torch.int32)
    try:
        make_attention_window_plan(malformed, columns[:1], (3, 32))
    except ValueError:
        pass
    else:
        raise AssertionError("Expected malformed CSR rejection")
    print("Tensor Core QK tiles and SIMT tail pass odd-width reference and Graph checks", flush=True)


def check_attention_window_output():
    """Check direct BF16 storage on each hybrid output allocation path."""
    cases = (
        [list(range(32))] * 16,
        [list(range(32))] * 16 + [[0, 2, 31], []],
        [list(range(32))] * 16 + [[]],
        [[]] + [list(range(32))] * 15,
        [list(range(32))] * 16 + [list(range(700)), []],
        [[0, 2, 31], []],
        [[]] * 17,
    )
    for edges in cases:
        degrees = torch.tensor([len(row) for row in edges], dtype=torch.int32)
        offsets = torch.cat((torch.zeros(1, dtype=torch.int32), degrees.cumsum(0, dtype=torch.int32)))
        columns = torch.tensor([col for row in edges for col in row], dtype=torch.int32)
        plan = make_attention_window_plan(offsets, columns, (len(edges), 700)).to("cuda")
        q, k, v = (torch.randn(shape, device="cuda", dtype=torch.bfloat16)
                   for shape in ((len(edges), 64), (700, 64), (700, 67)))
        empty_rows = degrees.cuda() == 0
        for options in ({}, {"single_launch": True}, {"fuse_remainder_fill": False}):
            def direct():
                return sampled_csr_attention_hybrid(q, k, v, plan, output_dtype=torch.bfloat16, **options)

            actual = direct()
            expected = sampled_csr_attention_hybrid(q, k, v, plan, **options).bfloat16()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = direct()
            v.neg_()
            actual.fill_(float("nan"))
            graph.replay()
            expected = sampled_csr_attention_hybrid(q, k, v, plan, **options).bfloat16()
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            assert (actual[empty_rows] == 0).all()
    print("Hybrid BF16 output, empty rows, oversized fallback and changed-input replay passed", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--profile", choices=(*MERGE_METHODS, *WORKSPACE_METHODS, *OUTPUT_METHODS, *METHODS, *BUCKET_METHODS, *ATTENTION_METHODS, *ATTENTION_TILES, *ATTENTION_SPLITS, *ATTENTION_PACKS, *ATTENTION_PACK_LIMITS, *ATTENTION_QK_TILES, *ATTENTION_ONLINE, *ATTENTION_PARALLEL, *ATTENTION_COMPACT, *WINDOW_QK_TILES))
    parser.add_argument("--profile-clock", choices=("eager-wall", "graph-gpu"), default="eager-wall")
    parser.add_argument("--attention-compact-sweep", action="store_true")
    parser.add_argument("--attention-parallel-sweep", action="store_true")
    parser.add_argument("--attention-online-sweep", action="store_true")
    parser.add_argument("--attention-qk-sweep", action="store_true")
    parser.add_argument("--attention-pack-limit-sweep", action="store_true")
    parser.add_argument("--attention-pack-sweep", action="store_true")
    parser.add_argument("--attention-split-sweep", action="store_true")
    parser.add_argument("--attention-tile-sweep", action="store_true")
    parser.add_argument("--window-compact-keys", action="store_true")
    parser.add_argument("--window-adaptive-keys", action="store_true")
    parser.add_argument("--window-min-edges", type=int, default=128)
    parser.add_argument("--window-key-tile", type=int, choices=(32, 64, 128), default=32)
    parser.add_argument("--window-launch-sweep", action="store_true")
    parser.add_argument("--window-qk-sweep", action="store_true")
    parser.add_argument("--window-feature-width", type=int, default=64)
    parser.add_argument("--attention-windows", action="store_true")
    parser.add_argument("--window-fixture", choices=("clustered", "mixed", "variable-keys"))
    parser.add_argument("--clustered-windows", type=int, choices=range(257), metavar="0..256")
    parser.add_argument("--attention", action="store_true")
    parser.add_argument("--compare-merge", choices=tuple(ATTENTION_COMPACT))
    parser.add_argument("--compare-workspace", choices=tuple(ATTENTION_COMPACT))
    parser.add_argument("--compare-output", choices=(*ATTENTION_QK_TILES, *ATTENTION_COMPACT, *WINDOW_OUTPUT_METHODS))
    parser.add_argument("--value-dtype", choices=("fp32", "bf16", "widened-bf16"), default="fp32")
    parser.add_argument("--value-width", type=int, default=64)
    parser.add_argument("--bucket-sweep", action="store_true")
    args = parser.parse_args()
    if args.value_width < 1:
        parser.error("--value-width must be positive")
    window_qk = args.window_qk_sweep or args.profile in WINDOW_QK_TILES
    if not 1 <= args.window_feature_width <= 128 or (args.window_feature_width != 64 and not window_qk):
        parser.error("A custom window feature width from 1 to 128 requires a QK window sweep")
    if window_qk and (args.compare_output or args.compare_workspace or args.compare_merge
                      or (args.profile and args.profile not in WINDOW_QK_TILES)):
        parser.error("Choose only a window QK variant for this sweep")
    tile_sweep = args.attention_tile_sweep or args.profile in ATTENTION_TILES
    split_sweep = args.attention_split_sweep or args.profile in ATTENTION_SPLITS
    compact_sweep = (args.attention_compact_sweep or args.profile in ATTENTION_COMPACT
                     or args.compare_output in ATTENTION_COMPACT or bool(args.compare_workspace or args.compare_merge))
    parallel_sweep = compact_sweep or args.attention_parallel_sweep or args.profile in ATTENTION_PARALLEL
    online_sweep = parallel_sweep or args.attention_online_sweep or args.profile in ATTENTION_ONLINE
    window_output = args.compare_output in WINDOW_OUTPUT_METHODS
    qk_sweep = (online_sweep or args.attention_qk_sweep or args.profile in ATTENTION_QK_TILES
                or (bool(args.compare_output) and not window_output))
    pack_limits = args.attention_pack_limit_sweep or args.profile in ATTENTION_PACK_LIMITS
    pack_sweep = pack_limits or args.attention_pack_sweep or args.profile in ATTENTION_PACKS
    packs = {**ATTENTION_PACKS, **ATTENTION_PACK_LIMITS} if pack_limits else ATTENTION_PACKS
    if (tile_sweep or split_sweep or pack_sweep or qk_sweep or window_output or window_qk) and args.value_width > 128:
        parser.error("The attention tile sweep supports value widths up to 128")
    windows = (args.attention_windows or args.window_launch_sweep or window_output or window_qk
               or args.profile in (WINDOW_METHOD, WINDOW_ZERO_CONTROL, WINDOW_SIMT_W4, *WINDOW_LAUNCH_METHODS, "window-simt-control")
               or args.window_fixture is not None or args.clustered_windows is not None)
    if sum(x is not None for x in (args.window_fixture, args.clustered_windows, args.matrix)) > 1:
        parser.error("Choose one matrix or window fixture")
    attention = windows or args.attention or tile_sweep or split_sweep or pack_sweep or qk_sweep or args.profile in ATTENTION_METHODS
    if sum(map(bool, (args.compare_workspace, args.compare_output, args.compare_merge))) > 1:
        parser.error("Choose one attention comparison")
    if args.profile in MERGE_METHODS and not args.compare_merge:
        parser.error("A merge profile requires --compare-merge")
    if args.compare_merge and args.profile and args.profile not in MERGE_METHODS:
        parser.error("--compare-merge requires a merge profile")
    if args.profile in WORKSPACE_METHODS and not args.compare_workspace:
        parser.error("A workspace profile requires --compare-workspace")
    if args.compare_workspace and args.profile and args.profile not in WORKSPACE_METHODS:
        parser.error("--compare-workspace requires a workspace profile")
    if args.profile in OUTPUT_METHODS and not args.compare_output:
        parser.error("An output profile requires --compare-output")
    if args.compare_output and args.profile and args.profile not in OUTPUT_METHODS:
        parser.error("--compare-output requires an output profile")
    if attention and args.profile and args.profile not in (*MERGE_METHODS, *WORKSPACE_METHODS, *OUTPUT_METHODS, *ATTENTION_METHODS, *ATTENTION_TILES, *ATTENTION_SPLITS, *packs, *ATTENTION_QK_TILES, *ATTENTION_ONLINE, *ATTENTION_PARALLEL, *ATTENTION_COMPACT, *WINDOW_QK_TILES):
        parser.error("--attention requires an attention profile")
    bucket_sweep = attention or args.bucket_sweep or args.profile in BUCKET_METHODS
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(1162 + args.phase)
    if args.matrix:
        offsets, cols, _, (m, n) = load_matrix(args.matrix)
    elif args.window_fixture or args.clustered_windows is not None:
        m = n = 4096
        rng = torch.Generator().manual_seed(531 + args.phase)
        row = torch.arange(m)[:, None]
        window = row // 16
        if args.window_fixture == "variable-keys":
            slots = torch.arange(128)[None, :]
            sizes = torch.tensor((32, 64, 128, 32))[window % 4]
            first = (row % 16) * (sizes // 16)
            selected = (slots < sizes) & ((slots - first).remainder(sizes) < 16)
            clustered = (window // 8) * 128 + slots
            local = clustered[selected].reshape(m, 16)
            spread = torch.arange(16)[None, :] * 256 + torch.randint(256, (m, 16), generator=rng)
            local = torch.where(window % 4 == 3, spread, local)
        else:
            selected = ((torch.arange(32)[None, :] + row) % 32) < 16
            clustered = (window // 2) * 32 + torch.arange(32)[None, :]
            local = clustered.expand(m, -1)[selected].reshape(m, 16)
            if args.window_fixture == "mixed" or args.clustered_windows is not None:
                spread = torch.arange(16)[None, :] * 256 + torch.randint(256, (m, 16), generator=rng)
                if args.clustered_windows is not None:
                    # The same seeded ranking nests the selected windows across coverage levels.
                    rank = torch.randperm(m // 16, generator=rng)
                    clustered_rows = rank[window] < args.clustered_windows
                else:
                    clustered_rows = window % 2 == 0
                local = torch.where(clustered_rows, local, spread)
        offsets = torch.arange(0, m * 16 + 1, 16, dtype=torch.int32)
        cols = local.reshape(-1).int()
    else:
        m = n = 4096
        mask = synthetic(m, 531 + args.phase, varying_density=True)
        offsets, cols = torch.from_numpy(mask.indptr).int(), torch.from_numpy(mask.indices).int()
    degrees = offsets.diff()
    rows = torch.arange(m, dtype=torch.int32).repeat_interleave(degrees).cuda()
    maximum = degrees.max().item() if degrees.numel() else 0
    full_width_fuses = (
        triton.next_power_of_2(max(1, maximum)) * max(
            triton.next_power_of_2(args.window_feature_width), triton.next_power_of_2(args.value_width)
        )
        <= 32768
    )
    if maximum > 1024:
        parser.error("The row plan supports degrees up to 1024")
    if maximum > 512 and not (qk_sweep or window_qk):
        parser.error("This K=64 fusion benchmark supports row degrees up to 512")
    if attention and not full_width_fuses and not window_qk and (
        not qk_sweep or tile_sweep or split_sweep or pack_sweep
    ):
        parser.error("For a wide mask use the QK sweep by itself")
    buckets = None
    compact_plans = {}
    compact_prepare_us = {}
    empty_rows = None
    bucket_prepare_us = 0
    if bucket_sweep:
        torch.cuda.synchronize()
        started = perf_counter()
        cpu_buckets = make_row_buckets(offsets)
        buckets = cpu_buckets.to("cuda")
        if attention:
            empty_rows = torch.nonzero(degrees == 0).flatten().int().cuda()
        torch.cuda.synchronize()
        bucket_prepare_us = (perf_counter() - started) * 1e6
    if compact_sweep:
        for name, (edges, cutoff) in ATTENTION_COMPACT.items():
            if triton.next_power_of_2(max(1, maximum)) > cutoff:
                started = perf_counter()
                compact_plans[name] = make_attention_edge_slots(offsets, cpu_buckets, edges, cutoff).to("cuda")
                torch.cuda.synchronize()
                compact_prepare_us[name] = (perf_counter() - started) * 1e6
    window_plan = None
    window_prepare_us = None
    if windows:
        torch.cuda.synchronize()
        started = perf_counter()
        window_plan = make_attention_window_plan(
            offsets, cols, (m, n), key_tile=args.window_key_tile, minimum=args.window_min_edges,
            adaptive_keys=args.window_adaptive_keys, compact_keys=args.window_compact_keys,
        ).to("cuda")
        torch.cuda.synchronize()
        window_prepare_us = (perf_counter() - started) * 1e6
    csr_upload_us = None
    if windows:
        torch.cuda.synchronize()
        started = perf_counter()
    offsets, cols = offsets.cuda(), cols.cuda()
    if windows:
        torch.cuda.synchronize()
        csr_upload_us = (perf_counter() - started) * 1e6
    degrees = degrees.cuda()
    a, b = (torch.randn((count, args.window_feature_width), dtype=torch.bfloat16, device="cuda")
            for count in (m, n))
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
    if attention:
        values = torch.randn((n, args.value_width), device="cuda",
                             dtype=torch.float32 if args.value_dtype == "fp32" else torch.bfloat16)
        if args.value_dtype == "widened-bf16":
            values = values.float()
        probabilities = methods["dispatch"]
        methods = {
            "dispatch-spmm": lambda: csr_spmm(offsets, cols, probabilities(), values),
            "dispatch-active-spmm": lambda: csr_spmm(
                offsets, cols, probabilities(), values, active_rows=buckets.row_ids,
                empty_rows=empty_rows, fuse_empty=True, num_warps=2,
            ),
            "fused-attention-fill": lambda: sampled_csr_attention(
                a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
            ),
            "fused-attention": lambda: sampled_csr_attention(a, b, values, offsets, cols, buckets),
        }
        if windows:
            if values.dtype != torch.bfloat16:
                parser.error("Window attention requires --value-dtype bf16")
            methods[WINDOW_METHOD] = lambda: sampled_csr_attention_hybrid(a, b, values, window_plan)
            methods[WINDOW_ZERO_CONTROL] = lambda: sampled_csr_attention_hybrid(
                a, b, values, window_plan, fuse_remainder_fill=False,
            )
            if args.window_launch_sweep or args.profile in (*WINDOW_LAUNCH_METHODS, WINDOW_SIMT_W4):
                methods[WINDOW_SIMT_W4] = lambda: sampled_csr_attention(
                    a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                    num_warps=4, rows_per_cta=4, pack_degree=32, block_v=64,
                )
                methods.update({
                    "hybrid-window-one-w4": lambda: sampled_csr_attention_hybrid(
                        a, b, values, window_plan, single_launch=True, remainder_warps=4,
                    ),
                    "hybrid-window-two-w4": lambda: sampled_csr_attention_hybrid(
                        a, b, values, window_plan, remainder_warps=4,
                    ),
                    "hybrid-window-one-w2": lambda: sampled_csr_attention_hybrid(
                        a, b, values, window_plan, single_launch=True, remainder_warps=2,
                    ),
                })
            methods["window-simt-control"] = lambda: sampled_csr_attention(
                a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                num_warps=2, rows_per_cta=4, pack_degree=32, block_v=64,
            )
        if tile_sweep:
            for name, (warps, tile) in ATTENTION_TILES.items():
                methods[name] = lambda warps=warps, tile=tile: sampled_csr_attention(
                    a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                    num_warps=warps, block_v=tile,
                )
        if split_sweep:
            for name, (degree, warps, tile) in ATTENTION_SPLITS.items():
                methods[name] = lambda degree=degree, warps=warps, tile=tile: sampled_csr_attention(
                    a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                    num_warps=warps, block_v=tile, split_degree=degree,
                )
        if pack_sweep:
            for name, (packed, warps, tile, degree) in packs.items():
                methods[name] = lambda packed=packed, warps=warps, tile=tile, degree=degree: sampled_csr_attention(
                    a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                    num_warps=warps, block_v=tile, rows_per_cta=packed, pack_degree=degree,
                )
        if not full_width_fuses:
            del methods["fused-attention"], methods["fused-attention-fill"]
        qk_tiles = {
            name: (k, warps, tile, degree)
            for name, (k, warps, tile, degree) in ATTENTION_QK_TILES.items()
            if triton.next_power_of_2(max(1, maximum)) * max(
                k, min(tile, triton.next_power_of_2(args.value_width)),
            ) <= 32768
        } if qk_sweep else {}
        if qk_sweep and not qk_tiles and not online_sweep:
            parser.error("No QK candidate fits the fused attention tile limit")
        for name, (k, warps, tile, degree) in qk_tiles.items():
            methods[name] = lambda k=k, warps=warps, tile=tile, degree=degree: sampled_csr_attention(
                a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                num_warps=warps, block_v=tile, rows_per_cta=4, pack_degree=degree, block_qk=k,
            )
        online_tiles = {
            name: (edges, k)
            for name, (edges, k) in ATTENTION_ONLINE.items()
            if edges < triton.next_power_of_2(max(1, maximum))
        } if online_sweep else {}
        if online_sweep and not online_tiles:
            parser.error("The maximum degree does not require online softmax")
        for name, (edges, k) in online_tiles.items():
            methods[name] = lambda edges=edges, k=k: sampled_csr_attention(
                a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                num_warps=4, block_v=16, rows_per_cta=4, pack_degree=64,
                block_qk=k, online_edges=edges,
            )
        if parallel_sweep:
            for name, (edges, cutoff) in ATTENTION_PARALLEL.items():
                if triton.next_power_of_2(max(1, maximum)) > cutoff:
                    methods[name] = lambda edges=edges, cutoff=cutoff: sampled_csr_attention(
                        a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                        num_warps=4, block_v=16, rows_per_cta=4, pack_degree=64,
                        block_qk=32, online_edges=edges, parallel_edges=True, split_above=cutoff,
                    )
        def compact_attention(slots, output_dtype=torch.float32, aligned_workspace=False, merge_warps=4):
            return sampled_csr_attention(
                a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                num_warps=4, block_v=16, rows_per_cta=4, pack_degree=64, block_qk=32,
                online_edges=slots.edge_tile, parallel_edges=True, split_above=slots.cutoff,
                edge_slots=slots, output_dtype=output_dtype, aligned_workspace=aligned_workspace,
                merge_warps=merge_warps,
            )

        for name, slots in compact_plans.items():
            methods[name] = lambda slots=slots: compact_attention(slots)
        if args.compare_merge:
            if args.compare_merge not in compact_plans:
                parser.error("The selected merge comparison is inapplicable to this mask")
            slots = compact_plans[args.compare_merge]
            methods = {name: lambda warps=warps: compact_attention(slots, merge_warps=warps)
                       for name, warps in MERGE_METHODS.items()}
        if args.compare_workspace:
            if args.compare_workspace not in compact_plans:
                parser.error("The selected workspace comparison is inapplicable to this mask")
            slots = compact_plans[args.compare_workspace]
            methods = {
                "interleaved-workspace": lambda: compact_attention(slots),
                "aligned-workspace": lambda: compact_attention(slots, aligned_workspace=True),
            }
        if args.compare_output:
            if window_output:
                def attention_output(dtype):
                    return sampled_csr_attention_hybrid(
                        a, b, values, window_plan, output_dtype=dtype,
                        single_launch=args.compare_output == "hybrid-window-one-w2",
                    )
            elif args.compare_output in compact_plans:
                def attention_output(dtype):
                    return compact_attention(compact_plans[args.compare_output], dtype)
            elif args.compare_output in qk_tiles:
                k, warps, tile, degree = qk_tiles[args.compare_output]

                def attention_output(dtype):
                    return sampled_csr_attention(
                        a, b, values, offsets, cols, buckets, empty_rows=empty_rows,
                        num_warps=warps, block_v=tile, rows_per_cta=4, pack_degree=degree,
                        block_qk=k, output_dtype=dtype,
                    )
            else:
                parser.error("The selected output comparison is inapplicable to this mask")

            methods = {
                "direct-bf16-output": lambda: attention_output(torch.bfloat16),
                "cast-bf16-output": lambda: attention_output(torch.float32).bfloat16(),
            }
        if qk_sweep and args.profile and args.profile not in methods:
            parser.error("The requested QK variant exceeds the fused attention tile limit")
        if window_qk:
            methods = {
                name: lambda tile=tile: sampled_csr_attention_hybrid(
                    a, b, values, window_plan, single_launch=True, qk_tile=tile,
                )
                for name, tile in WINDOW_QK_TILES.items()
            }
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                dtype="bfloat16", width=a.shape[1], rows=m, columns=n, nnz=cols.numel(), max_degree=maximum,
                value_width=args.value_width if attention else None,
                value_dtype=args.value_dtype if attention else None,
                output_comparison=args.compare_output, workspace_comparison=args.compare_workspace,
                merge_comparison=args.compare_merge,
                value_bytes=values.numel() * values.element_size() if attention else 0,
                phase=args.phase, matrix=args.matrix.name if args.matrix else args.window_fixture or "mixed-density",
                requested_clustered_windows=args.clustered_windows,
                window_plan=dict(windows=window_plan.starts.numel(), covered_edges=window_plan.covered_edges,
                                 key_tile=args.window_key_tile, minimum=args.window_min_edges,
                                 adaptive=args.window_adaptive_keys,
                                 compact_requested=args.window_compact_keys,
                                 key_dtype=str(window_plan.columns.dtype),
                                 groups=[(size, count) for size, count, _, _ in window_plan.tile_groups],
                                 bytes=window_plan.nbytes, prepare_us=window_prepare_us) if windows else None,
                original_csr_upload_us=csr_upload_us,
                profile=args.profile, profile_clock=args.profile_clock if args.profile else None, attention_tiles={
                    name: (warps, min(tile, triton.next_power_of_2(args.value_width)))
                    for name, (warps, tile) in ATTENTION_TILES.items()
                } if tile_sweep else {},
                compact_slots={
                    name: {"slots": plan.slot_rows.numel(), "plan_bytes": 4 * (
                        plan.slot_rows.numel() + plan.row_slots.numel()), "prepare_us": compact_prepare_us[name]}
                    for name, plan in compact_plans.items()
                },
                attention_online_tiles=online_tiles if attention else {},
                attention_qk_tiles=qk_tiles if attention else {},
                attention_packs=packs if pack_sweep else {},
                attention_splits={
                    name: {
                        "boundary": degree, "low_warps": warps, "high_warps": 4,
                        "value_tile": min(tile, triton.next_power_of_2(args.value_width)),
                        "low_rows": sum(count for size, _, count in buckets.bands if size <= degree),
                        "high_rows": sum(count for size, _, count in buckets.bands if size > degree),
                    }
                    for name, (degree, warps, tile) in ATTENTION_SPLITS.items()
                } if split_sweep else {},
                bands=buckets.bands if bucket_sweep else (),
                active_rows=buckets.row_ids.numel() if bucket_sweep else None,
                row_plan_bytes=buckets.row_ids.numel() * buckets.row_ids.element_size() if bucket_sweep else 0,
                empty_plan_bytes=empty_rows.numel() * empty_rows.element_size() if attention else 0,
                bucket_prepare_us=bucket_prepare_us,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    expected = expected_probabilities(a, b, rows, cols, degrees)
    if attention:
        weights = expected.double()[:, None]
        expected = torch.cat([
            torch.segment_reduce(weights * block[cols].double(), "sum", lengths=degrees).float()
            for block in values.split(16, dim=1)
        ], dim=1)
    if args.compare_merge:
        baseline = methods["merge-w4"]()
        differences = {}
        for name in ("merge-w1", "merge-w2"):
            candidate = methods[name]()
            torch.testing.assert_close(candidate, baseline, atol=4e-6, rtol=2e-5)
            differences[name] = (candidate - baseline).abs().max().item()
            del candidate
        meta["merge_max_abs_vs_w4"] = differences
        del baseline
    if args.compare_workspace:
        baseline = methods["interleaved-workspace"]()
        aligned = methods["aligned-workspace"]()
        torch.testing.assert_close(aligned, baseline, atol=4e-6, rtol=2e-5)
        meta["aligned_max_abs_vs_interleaved"] = (aligned - baseline).abs().max().item()
        del baseline, aligned
    if args.compare_output:
        output_fp32 = attention_output(torch.float32)
        torch.testing.assert_close(output_fp32, expected, atol=4e-5 if window_output else 4e-6, rtol=2e-5)
        direct = methods["direct-bf16-output"]()
        cast = output_fp32.bfloat16()
        if not (torch.isfinite(direct).all() and torch.isfinite(cast).all()):
            raise AssertionError("BF16 output comparison requires finite results")
        direct_bits, cast_bits = (x.view(torch.int16).int() for x in (direct, cast))
        direct_order = torch.where(direct_bits < 0, -(direct_bits & 0x7fff), direct_bits)
        cast_order = torch.where(cast_bits < 0, -(cast_bits & 0x7fff), cast_bits)
        bit_distance = (direct_order - cast_order).abs()
        absolute_difference = (direct.float() - cast.float()).abs()
        meta["output_bit_differences"] = (direct_bits != cast_bits).count_nonzero().item()
        meta["output_max_abs_vs_cast"] = absolute_difference.max().item() if direct.numel() else 0.0
        # Near zero, a small FP32 reduction difference can span several BF16 values.
        multiple_steps = (bit_distance > 1) & (absolute_difference > 0)
        meta["output_more_than_one_bf16_step"] = multiple_steps.count_nonzero().item()
        if (multiple_steps & (absolute_difference > 4e-6)).any():
            raise AssertionError("Direct BF16 storage exceeded one encoding step and the absolute tolerance")
        del direct, cast, output_fp32, direct_bits, cast_bits, direct_order, cast_order
        del bit_distance, absolute_difference, multiple_steps
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (args.out / "quality.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("method", "max_abs", "peak_tensor_bytes"))
        for name, run in methods.items():
            output = run()
            if args.compare_output:
                assert output.dtype == torch.bfloat16
            else:
                assert output.dtype == torch.float32
                torch.testing.assert_close(output, expected,
                                           atol=4e-5 if name in (WINDOW_METHOD, WINDOW_ZERO_CONTROL, *WINDOW_LAUNCH_METHODS, *WINDOW_QK_TILES) else 4e-6 if attention else 2e-6,
                                           rtol=2e-5)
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
        run = methods[args.profile]
        graph = capture(run) if args.profile_clock == "graph-gpu" else None
        if graph is not None:
            run = graph.replay
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for _ in range(32):
                run()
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
            batches = len(names) if split_sweep or pack_sweep or qk_sweep else 2 * len(names)
            if args.compare_output or args.compare_workspace or args.compare_merge or (attention and not (split_sweep or pack_sweep or qk_sweep)):
                batches = 12
            for repeat in range(batches):
                pivot = (args.phase + repeat) % len(names)
                for name in names[pivot:] + names[:pivot]:
                    run = graphs[name].replay if clock == "graph-gpu" else methods[name]
                    writer.writerow((name, clock, repeat + 1, round(sample(run, clock, 12, start, end), 4)))
    print(meta["matrix"], meta["nnz"], "passed", flush=True)


if __name__ == "__main__":
    main()
