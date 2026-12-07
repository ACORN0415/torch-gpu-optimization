"""Compare separate scores with feature-tiled fused CSR normalization."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import (
    _dispatch_bands, _write_row, make_row_buckets, sampled_csr_softmax_bucketed,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_producer_bench import peak_bytes
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm import csr_spmm
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@triton.jit
def _band_feature_softmax(q, k, offsets, columns, out, rows, ends, TILES: tl.constexpr,
                          FEATURES: tl.constexpr, WIDTH: tl.constexpr, SCALE: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.load(rows + pid).to(tl.int64)
    first = tl.load(offsets + row).to(tl.int64)
    stop = tl.load(offsets + row + 1).to(tl.int64)
    begin = 0
    for band in tl.static_range(len(TILES)):
        end = ends[band]
        if (pid >= begin) & (pid < end):
            _write_row(q, k, None, columns, out, row, first, stop, TILES[band],
                       WIDTH, FEATURES[band], SCALE, True)
        begin = end


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path)
    mode.add_argument("--profile", choices=("separate", "tile16", "tile32", "band"))
    parser.add_argument("--band-tiling", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    offsets, columns, _, shape = load_matrix(args.matrix)
    cpu_plan = make_row_buckets(offsets)
    selected, degrees, sampled = choose_rows(
        offsets, columns, args.seed, required_rows=offsets.diff().topk(8).indices,
    )
    plan = cpu_plan.to("cuda")
    offsets, columns = offsets.cuda(), columns.cuda()
    width, value_width = 79, 67
    q, k, v = (torch.randn((rows, dim), device="cuda", dtype=torch.bfloat16) * 0.5
               for rows, dim in ((shape[0], width), (shape[1], width), (shape[1], value_width)))
    tiles = tuple(size for size, _, _ in plan.bands)
    ends = tuple(begin + count for _, begin, count in plan.bands)
    assert max(tiles) * 128 > 32768 and max(tiles) * 32 <= 32768
    target = torch.empty((shape[0], value_width), device="cuda")

    def probabilities(tile):
        if tile is None:
            return sampled_csr_softmax_bucketed(q, k, offsets, columns, plan, single_launch=True)
        result = torch.empty(columns.shape, device="cuda", dtype=torch.float32)
        if tile == "band":
            features = tuple(min(128, 16384 // degree) for degree in tiles)
            _band_feature_softmax[(plan.row_ids.numel(),)](
                q, k, offsets, columns, result, plan.row_ids, ends, tiles, features,
                width, width**-0.5, num_warps=4,
            )
            return result
        _dispatch_bands[(plan.row_ids.numel(),)](
            q, k, offsets, columns, result, plan.row_ids, ends, tiles, width, tile, width**-0.5,
            A_PITCH=q.stride(0), B_PITCH=k.stride(0), num_warps=4,
        )
        return result

    def run(tile):
        return csr_spmm(offsets, columns, probabilities(tile), v, out=target)

    modes = {"separate": None, "tile16": 16, "tile32": 32}
    if args.band_tiling or args.profile == "band":
        modes["band"] = "band"
    scores_ref, output_ref = reference(q[selected], k, v, degrees, sampled)
    sample_offsets = offsets[selected].repeat_interleave(degrees)
    group_starts = (degrees.cumsum(0) - degrees).repeat_interleave(degrees)
    ids = torch.arange(sampled.numel(), device=q.device) + sample_offsets - group_starts
    peaks, graphs = {}, {}
    for label, tile in modes.items():
        torch.testing.assert_close(probabilities(tile)[ids], scores_ref, atol=4e-5, rtol=5e-5)
        torch.testing.assert_close(run(tile)[selected], output_ref, atol=4e-5, rtol=5e-5)
        peaks[label] = peak_bytes(lambda: run(tile))
        graphs[label], result = capture(lambda: repeat(lambda: run(tile), 32))
        assert result is target
    if args.profile:
        profile_graph(graphs[args.profile])
        return

    q.neg_()
    v.mul_(0.5)
    _, output_ref = reference(q[selected], k, v, degrees, sampled)
    for graph in graphs.values():
        target.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(target[selected], output_ref, atol=4e-5, rtol=5e-5)
        assert torch.isfinite(target).all()
    rng = random.Random(args.seed)
    timings = {label: [] for label in modes}
    for _ in range(11):
        for label in rng.sample(list(modes), len(modes)):
            timings[label].append(timed_replay(graphs[label], 32))
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("matrix", "seed", "method", "max_degree", "peak_extra_bytes", "graph_us"))
        writer.writerows((args.matrix.name, args.seed, label, plan.max_degree, peaks[label],
                          round(median(timings[label]), 3)) for label in modes)


if __name__ == "__main__":
    main()
