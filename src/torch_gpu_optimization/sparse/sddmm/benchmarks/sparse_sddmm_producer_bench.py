"""Measure GEMM and SpMM writing features directly at an aligned row pitch."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median

import torch
import triton

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import DTYPES, profile_graph
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_tile_tail_bench import check_output, wide_reference
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import bind_sampled_dot_hybrid, make_hybrid_plan
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (
    bind_hybrid_spmm, group_empty_spmm_rows, make_spmm_tiles,
)
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


GEOMETRIES = ((4, 1), (8, 4), (32, 4))
LAYOUTS = ("contiguous", "pitched", "copy")


def feature_buffer(rows, width, alignment, dtype):
    return torch.empty((rows, triton.cdiv(width, alignment) * alignment), device="cuda", dtype=dtype)[:, :width]


def producer(kind, shape, width, reduction, dtype, seed, sparse):
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def rand(*dims):
        return torch.randn(dims, device="cuda", dtype=dtype, generator=rng)

    if kind == "gemm":
        inputs = tuple(rand(rows, reduction) for rows in shape)
        weights = tuple(rand(reduction, width) * (reduction ** -0.5) for _ in shape)

        def bind(out, _alignment):
            return tuple(partial(torch.mm, x, w, out=y) for x, w, y in zip(inputs, weights, out))
    else:
        offsets, cols, plan, normalization = sparse
        inputs = tuple(rand(shape[1], width) for _ in shape)
        weights = tuple((rand(cols.numel()).float() * normalization).to(dtype) for _ in shape)

        def bind(out, alignment):
            return tuple(bind_hybrid_spmm(offsets, cols, w, x, plan, out=y,
                                          output_dtype=dtype, output_alignment=alignment, small_tail=True)
                         for w, x, y in zip(weights, inputs, out))

    return inputs, bind


def bind_pipeline(writers, reader, sources=None, targets=None):
    def run():
        for write in writers:
            write()
        if sources is not None:
            for source, target in zip(sources, targets):
                target.copy_(source)
        return reader()
    return run


def peak_bytes(run):
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    run()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


def sample_ids(offsets, cols, seed):
    positions = torch.randperm(cols.numel(), generator=torch.Generator().manual_seed(seed))[:8192].sort().values
    rows = torch.searchsorted(offsets[1:].long(), positions, right=True)
    return positions.cuda(), rows.cuda(), cols[positions].long().cuda()


def parity_error(actual, expected):
    delta = actual.double() - expected
    denominator = expected.norm()
    ratio = delta.norm() / denominator if denominator > 0 else delta.norm()
    return ratio.item(), delta.abs().max().item()


def experiment(plan, csr, sparse, kind, width, dtype, seed, args, rng):
    offsets, cols = csr
    inputs, bind = producer(kind, plan.shape, width, args.reduction, dtype, seed, sparse)
    contiguous, pitched = (tuple(feature_buffer(n, width, alignment, dtype) for n in plan.shape)
                            for alignment in (1, args.alignment))
    tight_bytes, pitched_bytes = (sum(x.untyped_storage().nbytes() for x in storage)
                                  for storage in (contiguous, pitched))
    writers = {label: bind(buf, alignment)
               for label, buf, alignment in (("contiguous", contiguous, 1), ("pitched", pitched, args.alignment))}
    out = torch.empty(plan.nnz, device="cuda", dtype=torch.float32)
    methods, layout_for = {}, {}
    for layout, (edges, warps) in product(LAYOUTS, GEOMETRIES):
        key = f"{layout}-e{edges}w{warps}"
        features = contiguous if layout == "contiguous" else pitched
        consumer = bind_sampled_dot_hybrid(*features, plan, out=out, fuse_tile_tail=True,
                                           tail_split_features=True, tail_fuse_queues=True,
                                           tail_edges_per_program=edges, tail_num_warps=warps)
        layout_for[key] = layout
        if layout == "copy":
            methods[key] = bind_pipeline(writers["contiguous"], consumer, contiguous, pitched)
        else:
            methods[key] = bind_pipeline(writers[layout], consumer)

    for write in writers["contiguous"]:
        write()
    positions, rows, cols = sample_ids(offsets, cols, seed)
    initial, _ = wide_reference(*contiguous, rows, cols)
    graphs, quality, peaks = {}, {}, {}
    limit = 16 if width >= 256 else 8
    for name, run in methods.items():
        if args.profile and args.profile != name:
            continue
        layout = layout_for[name]
        features = contiguous if layout == "contiguous" else pitched
        out.fill_(float("nan"))
        run()
        torch.testing.assert_close(torch.isfinite(out), torch.ones_like(out, dtype=torch.bool))
        expected, magnitude = wide_reference(*features, rows, cols)
        _, scaled_error = check_output(out[positions], expected, magnitude, max_scaled_error=limit)
        relative, maximum = parity_error(out[positions], initial)
        quality[name] = relative, maximum, scaled_error
        # Measure after warmup for every layout with the same fixed, preallocated buffers.
        peaks[name] = peak_bytes(run)
        graphs[name] = capture(partial(repeat, run, 32))[0]
    if args.profile:
        profile_graph(graphs[args.profile])
        return []

    inputs[0].mul_(-2)
    inputs[1].mul_(2)
    replay_reference = {}
    for layout, features in (("contiguous", contiguous), ("pitched", pitched)):
        for write in writers[layout]:
            write()
        replay_reference[layout] = wide_reference(*features, rows, cols)
    replay_errors = {}
    for name, graph in graphs.items():
        for feature in (*contiguous, *pitched):
            feature.fill_(float("nan"))
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(torch.isfinite(out), torch.ones_like(out, dtype=torch.bool))
        reference_layout = "pitched" if layout_for[name] == "pitched" else "contiguous"
        _, replay_errors[name] = check_output(out[positions], *replay_reference[reference_layout],
                                              max_scaled_error=limit)

    order = list(graphs)
    samples = {name: [] for name in order}
    for _ in range(9):
        rng.shuffle(order)
        for name in order:
            samples[name].append(timed_replay(graphs[name], 32))
    return [
        dict(producer=kind, width=width, dtype=str(dtype).split(".")[-1], seed=seed, minimum=args.minimum,
             reduction=args.reduction if kind == "gemm" else "", alignment=args.alignment,
             nnz=plan.nnz, tiles=len(plan.blocks), method=name, features_bytes=(
                 pitched_bytes if layout_for[name] == "pitched" else tight_bytes),
             staging_bytes=pitched_bytes if layout_for[name] == "copy" else 0,
             incremental_peak_bytes=peaks[name], checked_entries=positions.numel(),
             nrmse_vs_contiguous=quality[name][0], max_abs_vs_contiguous=quality[name][1],
             scaled_error=quality[name][2], replay_scaled_error=replay_errors[name], graph_us=median(timing),
             rounds_us=" ".join(f"{sample:.5f}" for sample in timing))
        for name, timing in samples.items()
    ]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=(79, 127, 257))
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=("bf16",))
    parser.add_argument("--seeds", type=int, nargs="+", default=(17, 83))
    parser.add_argument("--producers", choices=("gemm", "spmm"), nargs="+", default=("gemm", "spmm"))
    parser.add_argument("--minimum", type=int, default=64)
    parser.add_argument("--alignment", type=int, choices=(16, 32), default=16)
    parser.add_argument("--reduction", type=int, default=192)
    result = parser.add_mutually_exclusive_group(required=True)
    result.add_argument("--out", type=Path)
    result.add_argument("--profile", choices=tuple(f"{l}-e{e}w{w}" for l, (e, w) in product(LAYOUTS, GEOMETRIES)))
    args = parser.parse_args()
    if min(args.widths) < 1 or max(args.widths) > 1024 or args.reduction < 1:
        parser.error("expected widths from 1 through 1024 and positive GEMM reduction")
    if args.profile and any(len(values) != 1 for values in
                            (args.matrices, args.widths, args.dtypes, args.seeds, args.producers)):
        parser.error("profiling requires one condition")
    torch.set_num_threads(2)
    rng = random.Random(19)
    data = []
    for matrix in args.matrices:
        offsets, cols, _, shape = load_matrix(matrix)
        sddmm = make_hybrid_plan(offsets, cols, shape, minimum=args.minimum, panel_columns=True,
                                 column_bitmap=True, tail_order="csr", compact_tail=True,
                                 tail_row_segment_size=16, tail_row_min_run=8,
                                 compact_segment_destinations=True).to("cuda")
        if not sddmm.nnz:
            parser.error("benchmark requires a nonempty mask")
        sparse = None
        if "spmm" in args.producers:
            if shape[0] != shape[1]:
                parser.error("SpMM uses the same square CSR mask for both feature producers")
            tiles = make_spmm_tiles(offsets, cols, minimum=.125, cluster=True, compact=True)
            degree = offsets.diff()
            norm = degree.float().clamp_min(1).rsqrt().repeat_interleave(degree)
            sparse = offsets.cuda(), cols.cuda(), group_empty_spmm_rows(offsets, tiles).to("cuda"), norm.cuda()
        for kind, width, dtype, seed in product(args.producers, args.widths, args.dtypes, args.seeds):
            rows = experiment(sddmm, (offsets, cols), sparse, kind, width, DTYPES[dtype], seed, args, rng)
            data.extend(dict(matrix=matrix.name, **row) for row in rows)
            if rows:
                print(matrix.name, kind, width, dtype, seed,
                      {r["method"]: round(r["graph_us"], 3) for r in rows}, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
