"""Benchmark rowwise INT8 SDDMM across a complete static CSR mask."""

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
from torch_gpu_optimization.linear.linear_int8 import _quantize_rows
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_tile_tail_bench import check_output, wide_reference
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import _sampled_dot
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import (
    TAIL_EDGES, _sampled_dot_row_segments, _tile_destinations, bind_sampled_dot_hybrid, make_hybrid_plan,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


@triton.jit
def _int8_experiment_tiles(a, b, sa, sb, blocks, panel_cols, mapping, map_offsets, out, tile,
                          M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                          BK: tl.constexpr, MAP_KIND: tl.constexpr, A_PITCH: tl.constexpr, B_PITCH: tl.constexpr):
    lane = tl.arange(0, 16)
    row = tl.load(blocks + tile * 2).to(tl.int64) * 16 + lane
    if panel_cols is None:
        col = tl.load(blocks + tile * 2 + 1).to(tl.int64) * 16 + lane
    else:
        col = tl.load(panel_cols + tile * 16 + lane).to(tl.int64)
    feature = tl.arange(0, BK)
    accum_type: tl.constexpr = tl.int32 if sa is not None else tl.float32
    acc = tl.full((16, 16), 0, accum_type)
    for block in range(tl.cdiv(K, BK)):
        k = block * BK + feature
        x = tl.load(a + row[:, None] * A_PITCH + k[None, :], (row[:, None] < M) & (k[None, :] < K), 0)
        y = tl.load(b + col[:, None] * B_PITCH + k[None, :], (col[:, None] < N) & (k[None, :] < K), 0)
        acc = tl.dot(x, tl.trans(y), acc, out_dtype=accum_type)
    if sa is not None:
        scale_a = tl.load(sa + row, row < M, 0)
        scale_b = tl.load(sb + col, col < N, 0)
        acc = acc.to(tl.float32) * (scale_a[:, None] * scale_b[None, :])
    dest = _tile_destinations(mapping, map_offsets, tile, lane[:, None], lane[None, :], MAP_KIND)
    tl.store(out + dest, acc, dest >= 0)


@triton.jit
def _int8_experiment_hybrid(a, b, sa, sb, blocks, panel_cols, mapping, map_offsets, out, tile_count,
                           rows, cols, nnz_flat, flat_programs, segments, edge_indices, destinations,
                           row_bases, destination_bases, segment_destinations,
                           M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
                           E: tl.constexpr, F: tl.constexpr, SUFFIX: tl.constexpr,
                           MAP_KIND: tl.constexpr, GAPPED: tl.constexpr, A_PITCH: tl.constexpr, B_PITCH: tl.constexpr):
    pid = tl.program_id(0)
    if pid < tile_count:
        _int8_experiment_tiles(a, b, sa, sb, blocks, panel_cols, mapping, map_offsets, out,
                               pid.to(tl.int64), M, N, K, BK, MAP_KIND, A_PITCH, B_PITCH)
    elif pid - tile_count < flat_programs:
        _sampled_dot(a, b, rows, cols, out, nnz_flat, K, E, F, destinations, row_bases=row_bases,
                     ROW_GROUP=E, SUFFIX=SUFFIX, edge_indices=edge_indices, A_PITCH=A_PITCH, B_PITCH=B_PITCH,
                     program_offset=tile_count, destination_bases=destination_bases, scale_a=sa, scale_b=sb)
    elif segments is not None:
        _sampled_dot_row_segments(a, b, cols, segments, out, K, E, F, SUFFIX, A_PITCH, B_PITCH, destinations,
                                  GAPPED=GAPPED, program_offset=tile_count + flat_programs,
                                  destination_bases=destination_bases, destination_origin=nnz_flat,
                                  segment_destinations=segment_destinations, scale_a=sa, scale_b=sb)


def bind_experiment(a, b, scales, plan, out, block_k):
    """Bind a fused launch for panel-local features with unit inner strides."""
    sa, sb = scales
    if plan.mapping.dtype == torch.int64:
        map_kind = 3
    elif plan.map_offsets is not None:
        map_kind = 1
    else:
        map_kind = 2 if plan.mapping.shape[1] == 16 else 0
    tiles = len(plan.blocks)
    nnz_flat = plan.tail_rows.numel()
    flat_programs = triton.cdiv(nnz_flat, TAIL_EDGES)
    gapped = plan.tail_flat_edges is not None
    segment_programs = 0 if plan.tail_segments is None else len(plan.tail_segments) - int(not gapped)
    width = a.shape[1]
    features, suffix = triton.next_power_of_2(width), 0
    if features != width:
        features //= 2
        suffix = triton.next_power_of_2(width - features)
    if not tiles + flat_programs + segment_programs:
        return lambda: out
    launch = _int8_experiment_hybrid[(tiles + flat_programs + segment_programs,)]
    return partial(
        launch, a, b, sa, sb, plan.blocks, plan.tile_columns, plan.mapping, plan.map_offsets, out, tiles,
        plan.tail_rows, plan.tail_cols, nnz_flat, flat_programs, plan.tail_segments, plan.tail_flat_edges,
        plan.destinations if plan.destinations.numel() else None, plan.tail_row_bases,
        plan.tail_destination_bases, plan.tail_segment_destinations,
        *plan.shape, width, block_k, TAIL_EDGES, features, suffix, map_kind, gapped, a.stride(0), b.stride(0),
        num_warps=4,
    )


def make_inputs(shape, width, dtype, seed, distribution):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a, b = (torch.randn((size, width), dtype=dtype, device="cuda", generator=generator) for size in shape)
    if distribution == "outliers":
        for features in (a, b):
            features[::7, ::31] *= 24
            features[::31].zero_()
    return a, b


def setup_quantization(a, b):
    qa, qb = (torch.empty_like(values, dtype=torch.int8) for values in (a, b))
    sa, sb = (torch.empty(len(values), device=values.device, dtype=torch.float32) for values in (a, b))
    width = a.shape[1]

    def quantize():
        for value, q, scale in ((a, qa, sa), (b, qb, sb)):
            if len(value):
                _quantize_rows[(len(value),)](value, None, q, scale, width, triton.next_power_of_2(width), False)

    return qa, qb, (sa, sb), quantize


def errors(output, reference):
    delta = output.double() - reference
    norm = reference.norm()
    nrmse = delta.norm() / norm if norm > 0 else delta.norm()
    return nrmse.item(), delta.abs().max().item()


def profile_graph(graph):
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for _ in range(4):
            graph.replay()
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--features", type=int, nargs="+", default=(79, 128, 257, 512))
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=("fp16",))
    parser.add_argument("--distributions", choices=("normal", "outliers"), nargs="+", default=("normal",))
    parser.add_argument("--seeds", type=int, nargs="+", default=(13, 83))
    parser.add_argument("--minimum", type=int, default=64)
    parser.add_argument("--tile-k", type=int, nargs="+", choices=(32, 64, 128), default=(32, 64, 128))
    result = parser.add_mutually_exclusive_group(required=True)
    result.add_argument("--out", type=Path)
    result.add_argument("--profile")
    args = parser.parse_args()
    if min(args.features) < 1 or max(args.features) > 1024:
        parser.error("expected feature width in [1, 1024]")
    cases = (args.matrices, args.features, args.dtypes, args.distributions, args.seeds)
    if args.profile and any(len(item) != 1 for item in cases):
        parser.error("profiling takes one matrix, width, dtype, distribution and seed")
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rng = random.Random(94)
    records = []
    for path in args.matrices:
        offsets, cols, _, shape = load_matrix(path)
        cpu_plan = make_hybrid_plan(offsets, cols, shape, minimum=args.minimum, panel_columns=True,
                                    column_bitmap=True, tail_order="csr", compact_tail=True,
                                    tail_row_segment_size=16, tail_row_min_run=8, compact_segment_destinations=True)
        plan = cpu_plan.to("cuda")
        if not plan.nnz:
            raise ValueError("benchmark requires at least one CSR entry")
        for width, dtype, seed, distribution in product(args.features, args.dtypes, args.seeds, args.distributions):
            a, b = make_inputs(shape, width, DTYPES[dtype], seed, distribution)
            qa, qb, scales, quantize = setup_quantization(a, b)
            quantize()
            out = torch.empty(plan.nnz, device="cuda", dtype=torch.float32)
            native = bind_sampled_dot_hybrid(a, b, plan, out=out, fuse_tile_tail=True,
                                             tail_split_features=True, tail_fuse_queues=True)
            launches = {"native": native}
            for bk in args.tile_k:
                launches[f"fp-{bk}"] = bind_experiment(a, b, (None, None), plan, out, bk)
                prepared = bind_experiment(qa, qb, scales, plan, out, bk)
                launches[f"prepared-{bk}"] = prepared

                def dynamic(run=prepared):
                    quantize()
                    run()

                launches[f"dynamic-{bk}"] = dynamic
            positions = torch.randperm(plan.nnz, generator=torch.Generator().manual_seed(seed))[:8192].sort().values
            row = torch.searchsorted(offsets[1:].long(), positions, right=True).cuda()
            col = cols[positions].long().cuda()
            indices = positions.cuda()
            reference, magnitudes = wide_reference(a, b, row, col)
            quant64, quant_magnitude = wide_reference(qa, qb, row, col)
            scale = (scales[0][row].double() * scales[1][col].double())
            calibrated = quant64 * scale
            q_magnitudes = quant_magnitude * scale
            graphs, quality = {}, {}
            quant_output = None
            float_error_limit = 16.0 if width >= 256 else 8.0
            baseline_bytes = a.nbytes + b.nbytes
            quant_bytes = qa.nbytes + qb.nbytes + sum(v.nbytes for v in scales)
            for name, launch in launches.items():
                if args.profile and name != args.profile:
                    continue
                out.fill_(float("nan"))
                launch()
                assert torch.isfinite(out).all().item(), f"Missing or nonfinite outputs in {name}"
                approximate = name.startswith(("prepared", "dynamic"))
                if approximate:
                    if quant_output is None:
                        quant_output = out.clone()
                    else:
                        torch.testing.assert_close(out, quant_output, rtol=0, atol=0)
                actual = out[indices]
                _, scaled = check_output(actual, calibrated if approximate else reference,
                                         q_magnitudes if approximate else magnitudes,
                                         max_scaled_error=8.0 if approximate else float_error_limit)
                quality[name] = (*errors(actual, reference), scaled)
                graphs[name] = capture(partial(repeat, launch, 32))[0]
            if args.profile:
                if args.profile not in graphs:
                    parser.error("unknown profile method for this tile K set")
                profile_graph(graphs[args.profile])
                return
            # Both inputs change magnitude, and dynamic replay must refresh codes and scales.
            a.mul_(-2)
            b.mul_(2)
            for name, graph in graphs.items():
                if name.startswith("prepared"):
                    quantize()
                elif name.startswith("dynamic"):
                    qa.zero_()
                    qb.zero_()
                    for tensor in scales:
                        tensor.fill_(float("nan"))
                out.fill_(float("nan"))
                graph.replay()
                assert torch.isfinite(out).all().item(), f"Missing outputs after replay in {name}"
                approximate = name.startswith(("prepared", "dynamic"))
                if approximate:
                    torch.testing.assert_close(out, -4 * quant_output, rtol=0, atol=0)
                check_output(out[indices], -4 * (calibrated if approximate else reference),
                             4 * (q_magnitudes if approximate else magnitudes),
                             max_scaled_error=8.0 if approximate else float_error_limit)
            order = list(graphs)
            samples = {name: [] for name in order}
            for _ in range(9):
                rng.shuffle(order)
                for name in order:
                    samples[name].append(timed_replay(graphs[name], 32))
            for name, times in samples.items():
                value_bytes = quant_bytes if name.startswith("prepared") else baseline_bytes
                workspace_bytes = quant_bytes if name.startswith("dynamic") else 0
                records.append(dict(matrix=path.name, width=width, dtype=dtype, seed=seed,
                                    distribution=distribution, minimum=args.minimum, method=name, nnz=plan.nnz,
                                    tail=plan.tail_cols.numel(), tiles=len(plan.blocks), plan_bytes=plan.nbytes,
                                    feature_bytes=value_bytes, workspace_bytes=workspace_bytes,
                                    fp64_samples=indices.numel(), nrmse=quality[name][0], max_abs=quality[name][1],
                                    matched_scaled_error=quality[name][2],
                                    graph_us=median(times), rounds_us=" ".join(f"{x:.5f}" for x in times)))
            print(path.name, width, dtype, seed, distribution,
                  {key: round(median(times), 3) for key, times in samples.items()}, flush=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
