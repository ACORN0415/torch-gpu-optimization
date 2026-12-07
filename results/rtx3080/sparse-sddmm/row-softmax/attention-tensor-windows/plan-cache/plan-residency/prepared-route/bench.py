"""Run the measured CSR attention selector through real route preparation and replay."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows
from torch_gpu_optimization.sparse.attention.sparse_attention_execution_planner import (
    AttentionExecutionCandidate, AttentionExecutionCost, prepare_attention_execution,
)
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import make_row_buckets, sampled_csr_attention
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


CALLS = 32
HORIZONS = (1, 32, 256, 1024)
BASELINE = "csr-online-w4"
TOLERANCE = dict(atol=4e-5, rtol=5e-5)


def make_factories(offsets, columns, shape, device):
    def csr(warps):
        buckets = make_row_buckets(offsets).to(device)
        empty = torch.nonzero(offsets.diff() == 0).flatten().int().to(device)
        return partial(sampled_csr_attention, offsets=offsets.to(device), cols=columns.to(device),
                       plan=buckets, empty_rows=empty, num_warps=warps, rows_per_cta=4,
                       pack_degree=32, block_v=64, online_edges=32, block_qk=16, short_qk_tile=32)

    def hybrid(warps, mixed, limit=None):
        plan = make_attention_window_plan(offsets, columns, shape, minimum=128, key_tile=128,
                                          adaptive_keys=True, compact_keys=True).to(device, packed=True)
        return partial(sampled_csr_attention_hybrid, plan=plan, single_launch=mixed, remainder_warps=warps,
                       short_qk_tile=32, remainder_schedule="online", mixed_key_tile_limit=limit)

    factories = {}
    for warps in (2, 4):
        factories[f"csr-online-w{warps}"] = ("csr", partial(csr, warps))
        factories[f"hybrid-mixed-w{warps}"] = ("hybrid", partial(hybrid, warps, True))
        factories[f"hybrid-split-w{warps}"] = ("hybrid", partial(hybrid, warps, False))
        factories[f"mixed-up-to-64-w{warps}"] = ("hybrid", partial(hybrid, warps, True, 64))
    return factories


def measure_setup(factory):
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated()
    start = perf_counter()
    run = factory()
    torch.cuda.synchronize()
    return run, (perf_counter() - start) * 1e6, torch.cuda.memory_allocated() - allocated


def measure(matrix, seed, training, profile):
    offsets, columns, _, shape = load_matrix(matrix)
    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(seed)
    q, k, v = (torch.randn((count, width), dtype=torch.bfloat16, generator=generator, device=device)
               for count, width in ((shape[0], 33), (shape[1], 33), (shape[1], 67)))
    out = torch.empty((shape[0], v.shape[1]), dtype=torch.float32, device=device)
    factories = make_factories(offsets, columns, shape, device)
    setup_estimate = {}
    for family, name in (("csr", BASELINE), ("hybrid", "hybrid-mixed-w4")):
        estimates = []
        for _ in range(3):
            run, setup, memory = measure_setup(factories[name][1])
            estimates.append((setup, memory))
            del run
        setup_estimate[family] = median(x[0] for x in estimates), max(x[1] for x in estimates)

    selected_rows, lengths, keys = choose_rows(offsets, columns, seed,
                                                 required_rows=offsets.diff().topk(min(shape[0], 8)).indices)
    ref = factories[BASELINE][1]()
    full_reference = ref(q, k, v)
    torch.testing.assert_close(full_reference[selected_rows], reference(q[selected_rows], k, v, lengths, keys)[1],
                               **TOLERANCE)
    del ref
    q2 = q.neg()
    v2 = v * 0.5
    graphs = {}
    names = list(training)
    rng = random.Random(seed)
    setup_observed = {name: [] for name in names}
    for _ in range(3):
        rng.shuffle(names)
        for name in names:
            run, setup, _ = measure_setup(factories[name][1])
            setup_observed[name].append(setup)
            del run
    rng.shuffle(names)
    for name in names:
        run = factories[name][1]()
        out.fill_(float("nan"))
        assert run(q, k, v, out=out) is out
        torch.testing.assert_close(out, full_reference, **TOLERANCE)
        work = partial(run, q, k, v, out=out)
        graph, _ = capture(partial(repeat, work, CALLS))
        graphs[name] = (graph, run)

    replay_reference = graphs[BASELINE][1](q2, k, v2)
    torch.testing.assert_close(replay_reference[selected_rows],
                               reference(q2[selected_rows], k, v2, lengths, keys)[1], **TOLERANCE)
    q.copy_(q2)
    v.copy_(v2)
    for graph, _ in graphs.values():
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, replay_reference, **TOLERANCE)
    samples = {name: [] for name in names}
    for _ in range(9):
        rng.shuffle(names)
        for name in names:
            samples[name].append(timed_replay(graphs[name][0], CALLS))

    prepared_names = []
    candidates = []
    for name, call_us in training.items():
        family, factory = factories[name]
        setup_us, memory = setup_estimate[family]

        def track(name=name, factory=factory):
            prepared_names.append(name)
            return factory()

        candidates.append(AttentionExecutionCandidate(AttentionExecutionCost(name, setup_us, call_us, memory), track))

    budgets = {"unlimited": None, "smallest-plan": min(c.cost.resident_bytes for c in candidates)}
    records = []
    for (budget_name, budget), calls in product(budgets.items(), HORIZONS):
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        start = perf_counter()
        prepared = prepare_attention_execution(candidates, expected_reuse=calls, max_resident_bytes=budget)
        torch.cuda.synchronize()
        prepare_us = (perf_counter() - start) * 1e6
        observed_bytes = torch.cuda.memory_allocated() - allocated
        assert prepared_names == [prepared.cost.name]
        prepared_names.clear()

        actual = partial(prepared.run, q, k, v, out=out)
        torch.testing.assert_close(actual(), replay_reference, **TOLERANCE)
        start = perf_counter()
        graph, _ = capture(partial(repeat, actual, CALLS))
        torch.cuda.synchronize()
        capture_us = (perf_counter() - start) * 1e6
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, replay_reference, **TOLERANCE)
        if profile and calls == 1024 and budget is None:
            print(prepared.cost.name, flush=True)
            profile_graph(graph)
            return []
        measured_us = median(timed_replay(graph, CALLS) for _ in range(5))
        feasible = [c.cost.name for c in candidates if budget is None or c.cost.resident_bytes <= budget]
        # Compare the cost model's decision against independent timings of every feasible route.
        total = {name: median(setup_observed[name]) + calls * median(samples[name]) for name in feasible}
        fastest = min(total, key=total.__getitem__)
        observed = prepare_us + calls * measured_us
        records.append(dict(matrix=matrix.name, seed=seed, budget=budget_name, budget_bytes=budget, calls=calls,
                            chosen=prepared.cost.name, fastest=fastest, resident_bytes=prepared.cost.resident_bytes,
                            observed_bytes=observed_bytes, estimated_setup_us=round(prepared.cost.setup_us, 3),
                            estimated_call_us=round(prepared.cost.call_us, 5),
                            prepare_us=round(prepare_us, 3), capture_us=round(capture_us, 3),
                            call_us=round(measured_us, 5), chosen_total_us=round(observed, 3),
                            chosen_with_capture_us=round(observed + capture_us, 3),
                            chosen_independent_us=round(total[prepared.cost.name], 3),
                            fastest_independent_us=round(total[fastest], 3),
                            csr_independent_us=round(total[BASELINE], 3) if BASELINE in total else ""))
        del graph, actual, prepared
    print(matrix.name, seed, [(r["budget"], r["calls"], r["chosen"], r["fastest"]) for r in records], flush=True)
    return records


def load_training(path):
    samples = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["value_width"] != "67":
                continue
            key = row["matrix"], row["mode"]
            samples.setdefault(key, []).append(float(row["graph_us"]))
    result = {}
    for (matrix, route), times in samples.items():
        result.setdefault(matrix, {})[route] = median(times)
    return result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=(131, 181, 223))
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.profile and (len(args.matrices) != 1 or len(args.seeds) != 1):
        parser.error("Profiling requires one mask and one seed")
    torch.set_num_threads(2)
    training = load_training(args.training)
    records = [row for matrix, seed in product(args.matrices, args.seeds)
               for row in measure(matrix, seed, training[matrix.name], args.profile)]
    if args.out:
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
