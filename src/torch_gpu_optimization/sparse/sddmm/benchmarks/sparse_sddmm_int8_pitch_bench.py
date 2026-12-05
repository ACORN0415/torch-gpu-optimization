"""Measure the cost of aligned row pitches and fused INT8 input preparation."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.linear.linear_int8 import _int8_scale, _round_and_clamp_int8
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import (
    DTYPES, bind_experiment, make_inputs, profile_graph, setup_quantization,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_tile_tail_bench import check_output, wide_reference
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import bind_sampled_dot_hybrid, make_hybrid_plan
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@triton.jit
def _pack_rows(source, out, scales, block, length, K: tl.constexpr, PITCH: tl.constexpr,
               R: tl.constexpr, F: tl.constexpr):
    row = block.to(tl.int64) * R + tl.arange(0, R)
    col = tl.arange(0, F)
    mask = (row[:, None] < length) & (col[None, :] < K)
    values = tl.load(source + row[:, None] * K + col[None, :], mask, 0)
    if scales is not None:
        values = values.to(tl.float32)
        scale = _int8_scale(tl.max(tl.abs(values), axis=1))
        values = _round_and_clamp_int8(values, scale[:, None])
        tl.store(scales + row, scale, row < length)
    tl.store(out + row[:, None] * PITCH + col[None, :], values, mask)


@triton.jit
def _pack_feature_pair(a, b, pa, pb, sa, sb, m, n, first_blocks,
                       K: tl.constexpr, PITCH: tl.constexpr, R: tl.constexpr, F: tl.constexpr):
    block = tl.program_id(0)
    if block < first_blocks:
        _pack_rows(a, pa, sa, block, m, K, PITCH, R, F)
    else:
        _pack_rows(b, pb, sb, block - first_blocks, n, K, PITCH, R, F)


def bind_pack(a, b, pa, pb, scales, rows):
    m, width = a.shape
    n = b.shape[0]
    left_blocks = triton.cdiv(m, rows)
    blocks = left_blocks + triton.cdiv(n, rows)
    return partial(_pack_feature_pair[(blocks,)], a, b, pa, pb, *scales, m, n, left_blocks,
                   width, pa.stride(0), rows, triton.next_power_of_2(width), num_warps=4)


def pitched_like(tensor, alignment, dtype):
    rows, width = tensor.shape
    return torch.empty((rows, triton.cdiv(width, alignment) * alignment),
                       dtype=dtype, device=tensor.device)[:, :width]


def then(pack, launch):
    def run():
        pack()
        return launch()
    return run


def backing_bytes(*features):
    return sum(tensor.untyped_storage().nbytes() for tensor in features)


def experiment(plan, offsets, cols, args, width, dtype, seed, distribution, rng):
    a, b = make_inputs(plan.shape, width, DTYPES[dtype], seed, distribution)
    pa, pb = (pitched_like(x, args.alignment, x.dtype) for x in (a, b))
    qa, qb, scales, quantize = setup_quantization(a, b)
    pqa, pqb = (pitched_like(x, args.alignment, torch.int8) for x in (a, b))
    pitched_scales = tuple(torch.empty_like(s) for s in scales)
    out = torch.empty(plan.nnz, device="cuda", dtype=torch.float32)
    original_bytes = backing_bytes(a, b)
    float_bytes = backing_bytes(pa, pb)
    quant_bytes = backing_bytes(qa, qb, *scales)
    pitched_bytes = backing_bytes(pqa, pqb, *pitched_scales)
    kernels, workspaces = {}, {}

    def native(x, y, edges=8, warps=4):
        return bind_sampled_dot_hybrid(x, y, plan, out=out, fuse_tile_tail=True,
                                       tail_split_features=True, tail_fuse_queues=True,
                                       tail_edges_per_program=edges, tail_num_warps=warps)

    def copy():
        pa.copy_(a)
        pb.copy_(b)

    def add(name, launch, features, temporary=0):
        kernels[name] = launch
        workspaces[name] = features, temporary

    copy()
    quantize()
    add("float-contiguous", native(a, b), original_bytes)
    pitched_native = native(pa, pb)
    add("float-pitched", pitched_native, float_bytes)
    for edges, warps in ((4, 1), (32, 4)):
        add(f"float-contiguous-e{edges}w{warps}", native(a, b, edges, warps), original_bytes)
        add(f"float-pitched-e{edges}w{warps}", native(pa, pb, edges, warps), float_bytes)
    add("float-copy-torch", then(copy, pitched_native), original_bytes, float_bytes)
    for rows in args.pack_rows:
        pack_float = bind_pack(a, b, pa, pb, (None, None), rows)
        add(f"float-copy-{rows}", then(pack_float, pitched_native), original_bytes, float_bytes)
        packed_quantize = bind_pack(a, b, pqa, pqb, pitched_scales, rows)
        packed_quantize()
        torch.testing.assert_close(pqa, qa, rtol=0, atol=0)
        torch.testing.assert_close(pqb, qb, rtol=0, atol=0)
        for actual, expected in zip(pitched_scales, scales):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for bk in args.tile_k:
            run = bind_experiment(pqa, pqb, pitched_scales, plan, out, bk)
            add(f"int8-quantize-align-{rows}-k{bk}", then(packed_quantize, run), original_bytes, pitched_bytes)
            if args.fused_tight_control:
                pack_tight = bind_pack(a, b, qa, qb, scales, rows)
                tight = bind_experiment(qa, qb, scales, plan, out, bk)
                add(f"int8-quantize-tight-{rows}-k{bk}", then(pack_tight, tight), original_bytes, quant_bytes)

    refresh_pitched = bind_pack(a, b, pqa, pqb, pitched_scales, args.pack_rows[0])
    for bk in args.tile_k:
        add(f"float-tuned-k{bk}", bind_experiment(a, b, (None, None), plan, out, bk), original_bytes)
        add(f"float-pitched-k{bk}", bind_experiment(pa, pb, (None, None), plan, out, bk), float_bytes)
        run = bind_experiment(qa, qb, scales, plan, out, bk)
        add(f"int8-contiguous-k{bk}", run, quant_bytes)
        add(f"int8-quantize-original-k{bk}", then(quantize, run), original_bytes, quant_bytes)
        add(f"int8-pitched-k{bk}", bind_experiment(pqa, pqb, pitched_scales, plan, out, bk), pitched_bytes)

    if args.profile and args.profile not in kernels:
        raise ValueError(f"Unknown profile path {args.profile}")
    positions = torch.randperm(plan.nnz, generator=torch.Generator().manual_seed(seed))[:8192].sort().values
    row = torch.searchsorted(offsets[1:].long(), positions, right=True).cuda()
    col = cols[positions].long().cuda()
    positions = positions.cuda()
    reference, magnitudes = wide_reference(a, b, row, col)
    int_ref, int_magnitudes = wide_reference(qa, qb, row, col)
    scale = scales[0][row].double() * scales[1][col].double()
    int_ref *= scale
    int_magnitudes *= scale
    graphs, scaled_errors = {}, {}
    int_output = None
    for name, run in kernels.items():
        if args.profile and args.profile != name:
            continue
        out.fill_(float("nan"))
        run()
        assert torch.isfinite(out).all().item(), f"Invalid output on {name}"
        integer = name.startswith("int8")
        _, scaled_errors[name] = check_output(out[positions], int_ref if integer else reference,
                                             int_magnitudes if integer else magnitudes, max_scaled_error=16.0)
        if integer:
            if int_output is None:
                int_output = out.clone()
            else:
                torch.testing.assert_close(out, int_output, rtol=0, atol=0)
        graphs[name] = capture(partial(repeat, run, 32))[0]
    if args.profile:
        profile_graph(graphs[args.profile])
        return []

    a.mul_(-2)
    b.mul_(2)
    for name, graph in graphs.items():
        if name.startswith("float-copy"):
            pa.fill_(float("nan"))
            pb.fill_(float("nan"))
        elif name.startswith("float-pitched"):
            copy()
        elif name.startswith("int8-pitched"):
            refresh_pitched()
        elif name.startswith("int8-contiguous"):
            quantize()
        elif name.startswith("int8-quantize"):
            for buffer in (qa, qb, pqa, pqb):
                buffer.zero_()
            for scale_tensor in (*scales, *pitched_scales):
                scale_tensor.fill_(float("nan"))
        out.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(out).all().item(), f"Missing outputs on {name} replay"
        integer = name.startswith("int8")
        if integer:
            torch.testing.assert_close(out, -4 * int_output, rtol=0, atol=0)
        check_output(out[positions], -4 * (int_ref if integer else reference),
                     4 * (int_magnitudes if integer else magnitudes), max_scaled_error=16.0)

    copy()
    quantize()
    refresh_pitched()
    order = list(graphs)
    samples = {name: [] for name in order}
    for _ in range(9):
        rng.shuffle(order)
        for name in order:
            samples[name].append(timed_replay(graphs[name], 32))
    return [
        dict(width=width, dtype=dtype, seed=seed, distribution=distribution, minimum=args.minimum,
             tiles=len(plan.blocks), nnz=plan.nnz, alignment=args.alignment, method=name,
             feature_bytes=workspaces[name][0], workspace_bytes=workspaces[name][1],
             scaled_error=scaled_errors[name], graph_us=median(times), rounds_us=" ".join(f"{x:.5f}" for x in times))
        for name, times in samples.items()
    ]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--features", type=int, nargs="+", required=True)
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=("fp16",))
    parser.add_argument("--seeds", type=int, nargs="+", default=(13, 83))
    parser.add_argument("--distributions", choices=("normal", "outliers"), nargs="+", default=("normal",))
    parser.add_argument("--minimum", type=int, default=64)
    parser.add_argument("--alignment", type=int, choices=(8, 16, 32), default=16)
    parser.add_argument("--pack-rows", type=int, nargs="+", choices=(1, 4, 8, 16), default=(4, 8))
    parser.add_argument("--fused-tight-control", action="store_true",
                        help="Include one-launch quantization without changing the output pitch")
    parser.add_argument("--tile-k", type=int, nargs="+", choices=(32, 64, 128), default=(32, 128))
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile")
    args = parser.parse_args()
    if min(args.features) < 1 or max(args.features) > 1024:
        parser.error("feature width must be in [1, 1024]")
    if args.profile and any(len(values) != 1 for values in
                            (args.matrices, args.features, args.dtypes, args.seeds, args.distributions)):
        parser.error("profiling takes one matrix, width, dtype, distribution and seed")
    torch.set_num_threads(2)
    rng = random.Random(47)
    records = []
    for path in args.matrices:
        offsets, cols, _, shape = load_matrix(path)
        plan = make_hybrid_plan(offsets, cols, shape, minimum=args.minimum, panel_columns=True,
                                column_bitmap=True, tail_order="csr", compact_tail=True, tail_row_segment_size=16,
                                tail_row_min_run=8, compact_segment_destinations=True).to("cuda")
        if not plan.nnz:
            raise ValueError("benchmark requires at least one CSR entry")
        for width, dtype, seed, dist in product(args.features, args.dtypes, args.seeds, args.distributions):
            rows = experiment(plan, offsets, cols, args, width, dtype, seed, dist, rng)
            records.extend(dict(matrix=path.name, **row) for row in rows)
            if rows:
                print(path.name, width, dtype, seed, dist, {r["method"]: round(r["graph_us"], 3) for r in rows}, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
