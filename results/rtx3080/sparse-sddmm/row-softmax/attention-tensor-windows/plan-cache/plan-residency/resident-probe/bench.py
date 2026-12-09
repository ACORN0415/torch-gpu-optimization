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
KEY_MODES = ("mixed-up-to-64", "mixed-up-to-32", "cap-64", "cap-32")
PROBE_CALLS = 4
PROBE_ROUNDS = 3
EAGER_PROBE_CALLS = 2
QUEUE_DELAY_CYCLES = 6_000_000
STEADY_CALLS = 32


def sample_graphs(graphs, calls, rounds, rng):
    names = list(graphs)
    samples = {name: [] for name in names}
    for _ in range(rounds):
        rng.shuffle(names)
        for name in names:
            samples[name].append(timed_replay(graphs[name], calls))
    return samples


def separate_probe(runs, seed):
    graphs = {name: capture(partial(repeat, run, PROBE_CALLS))[0] for name, run in runs.items()}
    return sample_graphs(graphs, PROBE_CALLS, PROBE_ROUNDS, random.Random(seed))


def combined_probe(runs, seed, *, profile=False):
    order = list(runs)
    random.Random(seed).shuffle(order)
    events = {name: (torch.cuda.Event(enable_timing=True, external=True),
                     torch.cuda.Event(enable_timing=True, external=True)) for name in order}

    def timed_sequence():
        for name in order:
            before, after = events[name]
            before.record()
            repeat(runs[name], PROBE_CALLS)
            after.record()

    graph, _ = capture(timed_sequence)
    if profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            graph.replay()
            events[order[-1]][1].synchronize()
        finally:
            torch.cuda.profiler.stop()
        return None
    samples = {name: [] for name in runs}
    for _ in range(PROBE_ROUNDS):
        round_times = {name: 0.0 for name in order}
        for _ in range(2):
            graph.replay()
            events[order[-1]][1].synchronize()
            for name, (before, after) in events.items():
                round_times[name] += before.elapsed_time(after)
        for name in order:
            samples[name].append(round_times[name] * 1000 / (2 * PROBE_CALLS))
    if any(value <= 0 for timings in samples.values() for value in timings):
        raise RuntimeError("The captured probe did not record a positive interval")
    return samples


def eager_probe(runs, seed, *, rounds=PROBE_ROUNDS, delay_cycles=0, profile=False):
    order = list(runs)
    rng = random.Random(seed)
    events = []
    if profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
    try:
        queued = None
        if delay_cycles:
            ready = torch.cuda.Event()
            torch.cuda._sleep(delay_cycles)
            ready.record()
        for _ in range(rounds):
            rng.shuffle(order)
            for name in order:
                before = torch.cuda.Event(enable_timing=True)
                after = torch.cuda.Event(enable_timing=True)
                before.record()
                repeat(runs[name], EAGER_PROBE_CALLS)
                after.record()
                events.append((name, before, after))
        if delay_cycles:
            queued = not ready.query()
        events[-1][2].synchronize()
    finally:
        if profile:
            torch.cuda.profiler.stop()
    samples = {name: [] for name in runs}
    for name, before, after in events:
        samples[name].append(before.elapsed_time(after) * 1000 / EAGER_PROBE_CALLS)
    if any(value <= 0 for timings in samples.values() for value in timings):
        raise RuntimeError("The eager probe did not record a positive interval")
    return samples, queued


def short_eager_probe(runs, seed, *, profile=False):
    return eager_probe(runs, seed, rounds=1, profile=profile)


def queued_probe(runs, seed, *, profile=False):
    return eager_probe(runs, seed, rounds=1, delay_cycles=QUEUE_DELAY_CYCLES, profile=profile)


def benchmark(path, seed, value_width, profile, steady_only, compare_key_tiles, paired_warps, paired_window_values,
              compare_probes=False, compare_eager=False, compare_queue=False):
    offsets, columns, _, shape = load_matrix(path)
    cpu = make_attention_window_plan(offsets, columns, shape, minimum=128, key_tile=128,
                                     adaptive_keys=True, compact_keys=True)
    plan = cpu.to("cuda", packed=True)
    q, k, v = feed(plan, 33, value_width, seed, False)
    buckets = make_row_buckets(offsets).to("cuda")
    empty = torch.nonzero(offsets.diff() == 0).flatten().int().cuda()
    off, cols = offsets.cuda(), columns.cuda()
    out = torch.empty((shape[0], value_width), device="cuda")
    csr = partial(sampled_csr_attention, q, k, v, off, cols, buckets,
                  empty_rows=empty, num_warps=4, rows_per_cta=4, pack_degree=32, block_v=64,
                  online_edges=32, block_qk=16, short_qk_tile=32, out=out)
    hybrid = partial(sampled_csr_attention_hybrid, q, k, v, plan=plan,
                     remainder_schedule="online", remainder_warps=4, short_qk_tile=32, out=out)
    runs = {BASELINE: csr}
    plans = {BASELINE: None}
    if cpu.covered_edges:
        runs.update({"hybrid-mixed": partial(hybrid, single_launch=True),
                     "hybrid-split": partial(hybrid, single_launch=False)})
        plans.update({"hybrid-mixed": cpu, "hybrid-split": cpu})
        if compare_key_tiles:
            for cap in (64, 32):
                limited = f"mixed-up-to-{cap}"
                capped = f"cap-{cap}"
                runs[limited] = partial(hybrid, single_launch=True, mixed_key_tile_limit=cap)
                plans[limited] = cpu
                cap_cpu = make_attention_window_plan(offsets, columns, shape, minimum=128, key_tile=cap,
                                                     adaptive_keys=True, compact_keys=True)
                if cap_cpu.covered_edges:
                    runs[capped] = partial(hybrid, plan=cap_cpu.to("cuda", packed=True), single_launch=True)
                    plans[capped] = cap_cpu
        if paired_warps and not compare_key_tiles:
            runs["mixed-up-to-64"] = partial(hybrid, single_launch=True, mixed_key_tile_limit=64)
            plans["mixed-up-to-64"] = cpu
    if paired_window_values:
        for name, run in list(runs.items()):
            if name != BASELINE:
                tiled = f"{name}-split-v"
                runs[tiled] = partial(run, split_window_values=True)
                plans[tiled] = plans[name]
    if paired_warps:
        paired_runs, paired_plans = {}, {}
        for name, run in runs.items():
            argument = "num_warps" if name == BASELINE else "remainder_warps"
            for warps in (2, 4):
                label = f"{name}-w{warps}"
                paired_runs[label] = partial(run, **{argument: warps})
                paired_plans[label] = plans[name]
        runs, plans = paired_runs, paired_plans
    probe_profiles = {"combined-probe": combined_probe, "eager-probe": eager_probe,
                      "short-eager-probe": short_eager_probe, "queued-probe": queued_probe}
    if profile and profile not in probe_profiles and profile not in runs:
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

    if profile in probe_profiles:
        probe_profiles[profile](runs, seed, profile=True)
        return []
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

    combined = {}
    if steady_only:
        probe, chosen, probe_us = {name: [] for name in runs}, "", 0.0
    elif len(runs) > 1:
        if compare_probes or compare_queue:
            strategies = ((short_eager_probe, combined_probe, queued_probe) if compare_queue
                          else (separate_probe, combined_probe))
            if compare_eager or compare_queue:
                if compare_eager:
                    strategies += (eager_probe,)
                pivot = seed % len(strategies)
                strategies = strategies[pivot:] + strategies[:pivot]
            elif seed % 4 < 2:
                strategies = strategies[::-1]
            results = {}
            for measure in strategies:
                setup_start = perf_counter()
                result = measure(runs, seed)
                samples, filled = result if isinstance(result, tuple) else (result, None)
                winner = min(samples, key=lambda name: median(samples[name]))
                results[measure] = samples, winner, (perf_counter() - setup_start) * 1e6, filled
            base_probe = short_eager_probe if compare_queue else separate_probe
            probe, chosen, probe_us, _ = results[base_probe]
            combined, combined_chosen, combined_us, _ = results[combined_probe]
            if compare_eager:
                eager, eager_chosen, eager_us, _ = results[eager_probe]
            if compare_queue:
                queue, queue_chosen, queue_us, queue_filled = results[queued_probe]
        else:
            setup_start = perf_counter()
            probe = separate_probe(runs, seed)
            chosen = min(probe, key=lambda name: median(probe[name]))
            probe_us = (perf_counter() - setup_start) * 1e6
    else:
        chosen = next(iter(runs))
        probe, probe_us = {chosen: []}, 0.0
        combined, combined_chosen, combined_us = probe, chosen, 0.0
        eager, eager_chosen, eager_us = probe, chosen, 0.0
        queue, queue_chosen, queue_us, queue_filled = probe, chosen, 0.0, None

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
    print(path.name, value_width, seed, chosen, round(probe_us), {k: round(median(v), 2) for k, v in steady.items()},
          flush=True)
    properties = torch.cuda.get_device_properties(q.device)
    return [dict(matrix=path.name, seed=seed, gpu=properties.name, sm_count=properties.multi_processor_count,
                 capability=f"{properties.major}.{properties.minor}", rows=shape[0], edges=columns.numel(),
                 window_edges=cpu.covered_edges, windows=cpu.starts.numel(),
                 padded_window_edges=sum(16 * tile * count for tile, count, _, _ in cpu.tile_groups),
                 max_residual_degree=cpu.buckets.max_degree, mode=name, chosen=chosen,
                 probe_wall_us=round(probe_us, 3), graph_us=round(median(steady[name]), 5),
                 probe_samples_us=" ".join(f"{value:.5f}" for value in probe[name]),
                 graph_samples_us=" ".join(f"{value:.5f}" for value in steady[name]),
                 **(dict(candidate_window_edges=plans[name].covered_edges if plans[name] else 0,
                         candidate_tile_groups=" ".join(f"{tile}:{count}" for tile, count, _, _ in plans[name].tile_groups)
                         if plans[name] else "",
                         candidate_plan_bytes=plans[name].nbytes if plans[name] else 0)
                    if compare_key_tiles or paired_warps else {}),
                 **(dict(combined_chosen=combined_chosen, combined_probe_wall_us=round(combined_us, 3),
                         combined_probe_samples_us=" ".join(f"{value:.5f}" for value in combined[name]))
                    if compare_probes or compare_queue else {}),
                 **(dict(eager_chosen=eager_chosen, eager_probe_wall_us=round(eager_us, 3),
                         eager_probe_samples_us=" ".join(f"{value:.5f}" for value in eager[name]))
                    if compare_eager else {}),
                 **(dict(queue_chosen=queue_chosen, queue_probe_wall_us=round(queue_us, 3),
                         queue_filled=queue_filled,
                         queue_probe_samples_us=" ".join(f"{value:.5f}" for value in queue[name]))
                    if compare_queue else {}),
                 value_width=value_width)
            for name in runs]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(57, 83, 109))
    parser.add_argument("--value-widths", type=int, nargs="+", default=(67,))
    parser.add_argument("--steady-only", action="store_true", help="Skip the short calibration probe")
    parser.add_argument("--compare-probes", action="store_true",
                        help="Compare separate captures with a combined probe graph")
    parser.add_argument("--compare-eager", action="store_true",
                        help="Include an eager probe with no graph capture")
    parser.add_argument("--compare-queue", action="store_true",
                        help="Compare matched short eager probes with and without a GPU-side delay")
    parser.add_argument("--compare-key-tiles", action="store_true",
                        help="Compare limits on mixed and prepared window key tiles")
    parser.add_argument("--paired-warps", action="store_true", help="Time two and four warps in common rounds")
    parser.add_argument("--paired-window-values", action="store_true",
                        help="Time full and tiled Tensor Core value products in common rounds")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile")
    args = parser.parse_args()
    if any(not 1 <= width <= 128 for width in args.value_widths):
        parser.error("Value widths must be between 1 and 128")
    if args.compare_probes and (args.steady_only or args.profile):
        parser.error("Comparing probes requires a timing run with probes enabled")
    if args.compare_eager and not args.compare_probes:
        parser.error("The eager comparison also requires --compare-probes")
    if args.compare_queue and (args.compare_probes or args.steady_only or args.profile):
        parser.error("The queue comparison is a separate timing mode")
    if args.profile and (len(args.matrices) != 1 or len(args.seeds) != 1 or len(args.value_widths) != 1):
        parser.error("Profiling requires one matrix, one seed and one value width")
    modes = MODES
    if args.compare_key_tiles:
        modes += KEY_MODES
    elif args.paired_warps:
        modes += ("mixed-up-to-64",)
    if args.paired_window_values:
        modes += tuple(f"{mode}-split-v" for mode in modes if mode != BASELINE)
    if args.paired_warps:
        modes = tuple(f"{mode}-w{warps}" for mode in modes for warps in (2, 4))
    modes += ("combined-probe", "eager-probe", "short-eager-probe", "queued-probe")
    if args.profile and args.profile not in modes:
        parser.error("Available profiles: " + ", ".join(modes))
    torch.set_num_threads(2)
    rows = [row for path in args.matrices for width in args.value_widths for seed in args.seeds
            for row in benchmark(path, seed, width, args.profile, args.steady_only,
                                 args.compare_key_tiles, args.paired_warps, args.paired_window_values,
                                 args.compare_probes, args.compare_eager, args.compare_queue)]
    if args.out:
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
