"""Compare separate scores with feature-tiled fused CSR normalization."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import (
    _dispatch_bands, _row_probabilities, _write_row, make_row_buckets, sampled_csr_softmax_bucketed,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_producer_bench import peak_bytes
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import _sampled_dot_csr
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm import csr_spmm, make_segment_plan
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
    mode.add_argument("--profile", choices=("separate", "tile16", "tile32", "band",
                                            "segmented", "split128", "split256"))
    parser.add_argument("--band-tiling", action="store_true")
    parser.add_argument("--partition-rows", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    host_offsets, columns, _, shape = load_matrix(args.matrix)
    cpu_plan = make_row_buckets(host_offsets)
    selected, degrees, sampled = choose_rows(
        host_offsets, columns, args.seed, required_rows=host_offsets.diff().topk(8).indices,
    )
    plan = cpu_plan.to("cuda")
    offsets, columns = host_offsets.cuda(), columns.cuda()
    width, value_width = 79, 67
    q, k, v = (torch.randn((rows, dim), device="cuda", dtype=torch.bfloat16) * 0.5
               for rows, dim in ((shape[0], width), (shape[1], width), (shape[1], value_width)))
    tiles = tuple(size for size, _, _ in plan.bands)
    ends = tuple(begin + count for _, begin, count in plan.bands)
    assert max(tiles) * 128 > 32768 and max(tiles) * 32 <= 32768
    target = torch.empty((shape[0], value_width), device="cuda")
    partition = args.partition_rows or args.profile in ("segmented", "split128", "split256")
    row_partitions = {}
    if partition:
        torch.cuda.synchronize()
        host_degrees = host_offsets.diff()
        start = perf_counter()
        segments = make_segment_plan(host_offsets, 16)
        common_us = (perf_counter() - start) * 1e6
        for name, cutoff in (("segmented", 0), ("split128", 128), ("split256", 256)):
            start = perf_counter()
            short_bands = sum(tile <= cutoff for tile in tiles)
            short_rows = ends[short_bands - 1] if short_bands else 0
            long_segments = segments[host_degrees[segments[:, 0].long()] > cutoff]
            uploaded = long_segments.cuda()
            torch.cuda.synchronize()
            row_partitions[name] = (short_bands, short_rows, uploaded, common_us + (perf_counter() - start) * 1e6)

    def probabilities(tile):
        if tile is None:
            return sampled_csr_softmax_bucketed(q, k, offsets, columns, plan, single_launch=True)
        result = torch.empty(columns.shape, device="cuda", dtype=torch.float32)
        if tile in row_partitions:
            short_bands, short_rows, long_segments, _ = row_partitions[tile]
            if short_rows:
                _dispatch_bands[(short_rows,)](
                    q, k, offsets, columns, result, plan.row_ids, ends[:short_bands], tiles[:short_bands],
                    width, 128, width**-0.5, num_warps=4,
                )
            _sampled_dot_csr[(long_segments.shape[0],)](
                q, k, offsets, columns, result, long_segments, width, 16, 128, True,
                q.stride(0), k.stride(0), num_warps=4,
            )
            _row_probabilities[(plan.row_ids.numel() - short_rows,)](
                None, None, result, offsets, None, result, max(tiles), 1, 1, width**-0.5, False,
                row_ids=plan.row_ids, row_begin=short_rows, num_warps=4,
            )
            return result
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
    if partition:
        modes = {"separate": None, **{name: name for name in row_partitions}}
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
        header = ("matrix", "seed", "method", "max_degree", "peak_extra_bytes", "graph_us")
        writer.writerow(header + ("partition_prep_us", "segment_bytes") if partition else header)
        for label in modes:
            record = (args.matrix.name, args.seed, label, plan.max_degree, peaks[label],
                      round(median(timings[label]), 3))
            if partition:
                cost, size = 0, 0
                if label in row_partitions:
                    _, _, segments_gpu, preparation_us = row_partitions[label]
                    cost, size = round(preparation_us, 3), segments_gpu.nbytes
                record += (cost, size)
            writer.writerow(record)


if __name__ == "__main__":
    main()
