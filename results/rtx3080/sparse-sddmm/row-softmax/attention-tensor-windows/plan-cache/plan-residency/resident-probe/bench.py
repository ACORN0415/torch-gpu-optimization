"""Compare a short CUDA Graph probe with independent resident attention timings."""

import argparse
import csv
from functools import partial
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_long_row_bench import feed
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import make_row_buckets, sampled_csr_attention
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


BASELINE = "csr-online"
MODES = (BASELINE, "hybrid-mixed", "hybrid-split")
PROBE_CALLS = 4
STEADY_CALLS = 32


def sample_graphs(graphs, calls, rounds, rng):
    names = list(graphs)
    samples = {name: [] for name in names}
    for _ in range(rounds):
        rng.shuffle(names)
        for name in names:
            samples[name].append(timed_replay(graphs[name], calls))
    return samples


def benchmark(path, seed, profile, steady_only):
    offsets, columns, _, shape = load_matrix(path)
    cpu = make_attention_window_plan(offsets, columns, shape, minimum=128, key_tile=128,
                                     adaptive_keys=True, compact_keys=True)
    plan = cpu.to("cuda", packed=True)
    q, k, v = feed(plan, 33, 67, seed, False)
    buckets = make_row_buckets(offsets).to("cuda")
    empty = torch.nonzero(offsets.diff() == 0).flatten().int().cuda()
    off, cols = offsets.cuda(), columns.cuda()
    out = torch.empty((shape[0], 67), device="cuda")
    csr = partial(sampled_csr_attention, q, k, v, off, cols, buckets,
                  empty_rows=empty, num_warps=4, rows_per_cta=4, pack_degree=32, block_v=64,
                  online_edges=32, block_qk=16, short_qk_tile=32, out=out)
    hybrid = partial(sampled_csr_attention_hybrid, q, k, v, plan,
                     remainder_schedule="online", remainder_warps=4, short_qk_tile=32, out=out)
    runs = {BASELINE: csr}
    if cpu.covered_edges:
        runs.update({"hybrid-mixed": partial(hybrid, single_launch=True),
                     "hybrid-split": partial(hybrid, single_launch=False)})
    if profile and profile not in runs:
        raise ValueError(f"{path.name} has no eligible Tensor Core windows for {profile}")
    top = offsets.diff().topk(min(shape[0], 8)).indices
    selected, lengths, keys = choose_rows(offsets, columns, seed, required_rows=top)
    oracle = reference(q[selected], k, v, lengths, keys)[1]
    expected = csr().clone()
    tolerance = dict(atol=4e-5, rtol=5e-5)
    torch.testing.assert_close(expected[selected], oracle, **tolerance)
    for run in runs.values():
        out.fill_(float("nan"))
        assert run() is out
        torch.testing.assert_close(out, expected, **tolerance)
    torch.cuda.synchronize()

    if profile:
        graph, _ = capture(partial(repeat, runs[profile], STEADY_CALLS))
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            graph.replay()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return []

    setup_start = perf_counter()
    if steady_only:
        probe, chosen, probe_us = {name: [] for name in runs}, "", 0.0
    elif len(runs) > 1:
        probe_graphs = {name: capture(partial(repeat, run, PROBE_CALLS))[0] for name, run in runs.items()}
        probe = sample_graphs(probe_graphs, PROBE_CALLS, 3, random.Random(seed))
        chosen = min(probe, key=lambda name: median(probe[name]))
        del probe_graphs
        probe_us = (perf_counter() - setup_start) * 1e6
    else:
        probe, chosen, probe_us = {BASELINE: []}, BASELINE, 0.0

    # The evaluation uses separate captures, changed inputs and separate timing rounds.
    graphs = {name: capture(partial(repeat, run, STEADY_CALLS))[0] for name, run in runs.items()}
    q.neg_()
    v.mul_(0.5)
    expected = csr().clone()
    oracle = reference(q[selected], k, v, lengths, keys)[1]
    torch.testing.assert_close(expected[selected], oracle, **tolerance)
    for graph in graphs.values():
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, expected, **tolerance)
    steady = sample_graphs(graphs, STEADY_CALLS, 9, random.Random(seed + 1))
    print(path.name, seed, chosen, round(probe_us), {k: round(median(v), 2) for k, v in steady.items()},
          flush=True)
    properties = torch.cuda.get_device_properties(q.device)
    return [dict(matrix=path.name, seed=seed, gpu=properties.name, sm_count=properties.multi_processor_count,
                 capability=f"{properties.major}.{properties.minor}", rows=shape[0], edges=columns.numel(),
                 window_edges=cpu.covered_edges, windows=cpu.starts.numel(),
                 padded_window_edges=sum(16 * tile * count for tile, count, _, _ in cpu.tile_groups),
                 max_residual_degree=cpu.buckets.max_degree, mode=name, chosen=chosen,
                 probe_wall_us=round(probe_us, 3), graph_us=round(median(steady[name]), 5),
                 probe_samples_us=" ".join(f"{value:.5f}" for value in probe[name]),
                 graph_samples_us=" ".join(f"{value:.5f}" for value in steady[name]))
            for name in runs]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(57, 83, 109))
    parser.add_argument("--steady-only", action="store_true", help="Skip the short calibration probe")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile", choices=MODES)
    args = parser.parse_args()
    if args.profile and (len(args.matrices) != 1 or len(args.seeds) != 1):
        parser.error("Profiling requires one matrix and one seed")
    torch.set_num_threads(2)
    rows = [row for path in args.matrices for seed in args.seeds
            for row in benchmark(path, seed, args.profile, args.steady_only)]
    if args.out:
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
