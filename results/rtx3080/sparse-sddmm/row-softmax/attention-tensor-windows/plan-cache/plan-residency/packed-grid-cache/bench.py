"""Measure launch metadata reuse against the original inline packed grid code."""

import argparse
import csv
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention import sparse_row_softmax as current
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


EAGER_CALLS = 128
GRAPH_CALLS = 32
SCHEDULES = {
    "packed": dict(block_qk=16, block_v=16),
    "online": dict(online_edges=32, short_qk_tile=32),
    "split": dict(online_edges=32, parallel_edges=True),
    "slots": dict(online_edges=32, parallel_edges=True, aligned_workspace=True),
}
TOLERANCE = dict(atol=4e-5, rtol=5e-5)


def load_baseline(path):
    name = "torch_gpu_optimization.sparse.attention._inline_grid_baseline"
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def measure(path, seed, baseline, profile):
    offsets, columns, _, shape = load_matrix(path)
    cpu_plan = current.make_row_buckets(offsets)
    plan = cpu_plan.to("cuda")
    slots = current.make_attention_edge_slots(offsets, cpu_plan, 32, 32).to("cuda")
    if not slots.slot_rows.numel():
        raise ValueError(f"Expected split rows in {path}")
    gpu_offsets, gpu_columns = offsets.cuda(), columns.cuda()
    empty = (offsets.diff() == 0).nonzero(as_tuple=True)[0].int().cuda()
    generator = torch.Generator(device="cuda").manual_seed(seed)

    def features(rows, width):
        return torch.randn((rows, width), device="cuda", dtype=torch.bfloat16, generator=generator)

    q, k, v = features(shape[0], 33), features(shape[1], 33), features(shape[1], 67)
    out = torch.empty((shape[0], v.shape[1]), dtype=torch.float32, device=q.device)
    selected, lengths, keys = choose_rows(offsets, columns, seed,
                                          required_rows=offsets.diff().topk(min(shape[0], 8)).indices)
    runs, graphs = {}, {}
    for schedule, options in SCHEDULES.items():
        implementations = {"inline": baseline.sampled_csr_attention, "cache": current.sampled_csr_attention}
        for name, implementation in implementations.items():
            run = partial(implementation, q, k, v, gpu_offsets, gpu_columns, plan, empty_rows=empty,
                          rows_per_cta=2, edge_slots=slots if schedule == "slots" else None, out=out, **options)
            if profile and (schedule, name) != profile:
                continue
            run()
            label = schedule, name
            runs[label] = run
            graphs[label], _ = capture(partial(repeat, run, GRAPH_CALLS))
            if profile:
                profile_graph(graphs[label])
                return []

    q.neg_()
    v.mul_(0.5)
    oracle = reference(q[selected], k, v, lengths, keys)[1]
    for schedule in SCHEDULES:
        expected = runs[(schedule, "inline")]().clone()
        torch.testing.assert_close(expected[selected], oracle, **TOLERANCE)
        for name in ("inline", "cache"):
            key = schedule, name
            out.fill_(float("nan"))
            assert runs[key]() is out
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            out.fill_(float("nan"))
            graphs[key].replay()
            torch.testing.assert_close(out, expected, atol=0, rtol=0)

    sectors = ("submit", "wall", "capture", "graph")
    samples = {key: {sector: [] for sector in sectors} for key in runs}
    order = list(runs)
    rng = random.Random(seed)
    for _ in range(11):
        rng.shuffle(order)
        for key in order:
            run = runs[key]
            stats = current._packed_grid_layout.cache_info()
            torch.cuda.synchronize()
            start = perf_counter()
            repeat(run, EAGER_CALLS)
            submitted = perf_counter()
            torch.cuda.synchronize()
            done = perf_counter()
            after = current._packed_grid_layout.cache_info()
            if key[1] == "cache":
                assert after.hits - stats.hits == EAGER_CALLS and after.misses == stats.misses
            start_capture = perf_counter()
            captured, _ = capture(partial(repeat, run, GRAPH_CALLS))
            torch.cuda.synchronize()
            stop_capture = perf_counter()
            del captured
            values = ((submitted - start) * 1e6 / EAGER_CALLS, (done - start) * 1e6 / EAGER_CALLS,
                      (stop_capture - start_capture) * 1e6, timed_replay(graphs[key], GRAPH_CALLS))
            for kind, value in zip(sectors, values, strict=True):
                samples[key][kind].append(value)
    print(path.name, seed,
          {"/".join(key): round(median(metrics["submit"]), 2) for key, metrics in samples.items()},
          flush=True)
    return [dict(matrix=path.name, seed=seed, schedule=schedule, mode=name,
                 bands=len(plan.bands), max_degree=plan.max_degree,
                 **{f"{kind}_us": round(median(data), 5) for kind, data in metrics.items()},
                 **{f"{kind}_samples_us": " ".join(f"{value:.5f}" for value in data)
                    for kind, data in metrics.items()})
            for (schedule, name), metrics in samples.items()]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(57, 83, 109))
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile", choices=[f"{s}:{m}" for s, m in product(SCHEDULES, ("inline", "cache"))])
    args = parser.parse_args()
    baseline = load_baseline(args.baseline)
    torch.set_num_threads(2)
    if args.profile:
        if len(args.matrices) != 1 or len(args.seeds) != 1:
            parser.error("Profiling requires one matrix and one seed")
        measure(args.matrices[0], args.seeds[0], baseline, tuple(args.profile.split(":")))
        return
    rows = [row for path, seed in product(args.matrices, args.seeds)
            for row in measure(path, seed, baseline, None)]
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
