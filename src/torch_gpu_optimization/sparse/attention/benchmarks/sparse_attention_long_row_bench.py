"""Match whole-row and bounded online dispatch for hybrid CSR attention."""

import argparse
import csv
import faulthandler
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows, mixed_fixture
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_producer_bench import peak_bytes
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


SCHEDULES = ("whole", "auto", "online")


def long_row_fixture(size, degree):
    offsets, cols, shape = mixed_fixture(size)
    rows = list(cols.split(offsets.diff().tolist()))
    long_cols = torch.arange(degree, dtype=torch.int32)
    for row in range(16, size, 64):
        rows[row] = ((long_cols + row * 13) % size).sort().values
    lengths = (row.numel() for row in rows)
    return torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32), torch.cat(rows), shape


def feed(plan, width, value_width, seed, pitch):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    device = plan.starts.device

    def features(rows, size):
        return torch.randn((rows, size), device=device, dtype=torch.bfloat16, generator=generator)

    rows, keys = plan.shape
    if pitch:
        block = (width + 15) // 16 * 16
        query_storage = features(rows, 2 * block)
        key_storage = query_storage if rows == keys else features(keys, 2 * block)
        q, k = query_storage[:, :width], key_storage[:, block:block + width]
    else:
        q, k = features(rows, width), features(keys, width)
    return q, k, features(keys, value_width)


def record_condition(plan, sample, width, value_width, seed, mixed, args, rng):
    q, k, v = feed(plan, width, value_width, seed, args.pitched)
    selected, lengths, cols = sample

    def expected():
        return reference(q[selected], k, v, lengths, cols)[1]

    schedules = (args.cold or args.profile,) if args.cold or args.profile else args.schedules
    graphs, outputs, elapsed, allocator_peaks = {}, {}, {}, {}
    first_reference = expected()
    for schedule in schedules:
        run = partial(sampled_csr_attention_hybrid, q, k, v, plan, single_launch=mixed,
                      remainder_schedule=schedule)
        if args.cold:
            print("first-call-start", schedule, width, value_width, mixed, flush=True)
            faulthandler.dump_traceback_later(45, repeat=True)
        torch.cuda.synchronize()
        start = perf_counter()
        output = run()
        torch.cuda.synchronize()
        elapsed[schedule] = (perf_counter() - start) * 1000
        if args.cold:
            faulthandler.cancel_dump_traceback_later()
        assert torch.isfinite(output).all().item()
        torch.testing.assert_close(output[selected], first_reference, atol=4e-5, rtol=5e-5)
        allocator_peaks[schedule] = peak_bytes(run)
        graphs[schedule], outputs[schedule] = capture(partial(repeat, run, 32))
    if args.profile:
        profile_graph(graphs[args.profile])
        return []

    q.neg_()
    k.mul_(0.5)
    v.mul_(0.5)
    new_reference = expected()
    for name, graph in graphs.items():
        out = outputs[name]
        out.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(out).all().item()
        torch.testing.assert_close(out[selected], new_reference, atol=4e-5, rtol=5e-5)
    order = list(graphs)
    times = {name: [] for name in order}
    for _ in range(9):
        rng.shuffle(order)
        for name in order:
            times[name].append(timed_replay(graphs[name], 32))
    return [
        dict(width=width, value_width=value_width, seed=seed, mixed=mixed,
             q_pitch=q.stride(0), k_pitch=k.stride(0), mode=name, sample_rows=selected.numel(),
             sampled_max_degree=int(lengths.max().item()), max_remainder_degree=plan.buckets.max_degree,
             window_edges=plan.covered_edges, simt_edges=plan.remaining.numel(),
             first_call_ms=elapsed[name], cold_process=bool(args.cold),
             peak_bytes=allocator_peaks[name], graph_us=median(values),
             samples_us=" ".join(f"{t:.5f}" for t in values))
        for name, values in times.items()
    ]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", default=())
    parser.add_argument("--synthetic", type=int, nargs="+", default=(), metavar="SIZE")
    parser.add_argument("--degree", type=int, default=513)
    parser.add_argument("--widths", type=int, nargs="+", default=(33, 79, 128))
    parser.add_argument("--value-widths", type=int, nargs="+", default=(32,))
    parser.add_argument("--seeds", type=int, nargs="+", default=(57, 83))
    parser.add_argument("--minimum", type=int, default=96)
    parser.add_argument("--dispatch", choices=("both", "mixed", "split"), default="split")
    parser.add_argument("--pitched", action="store_true")
    parser.add_argument("--schedules", choices=SCHEDULES, nargs="+", default=SCHEDULES)
    parser.add_argument("--cold", choices=SCHEDULES)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile", choices=SCHEDULES)
    args = parser.parse_args()
    widths = (*args.widths, *args.value_widths)
    if min(widths) < 1 or max(widths) > 128 or not 1 <= args.degree <= 1024:
        parser.error("expected feature widths in [1, 128] and a degree in [1, 1024]")
    count = len(args.matrices) + len(args.synthetic)
    if count == 0 or any(size < max(args.degree, 128) for size in args.synthetic):
        parser.error("choose matrix files or synthetic sizes at least as large as degree and 128")
    dispatch = (False, True) if args.dispatch == "both" else (args.dispatch == "mixed",)
    if (args.cold and args.profile) or ((args.cold or args.profile) and
            (count != 1 or any(len(v) != 1 for v in (args.widths, args.value_widths, args.seeds, dispatch)))):
        parser.error("cold and profiling runs each require one condition")
    torch.set_num_threads(2)
    rng = random.Random(99)
    records = []

    def fixtures():
        for path in args.matrices:
            offsets, cols, _, shape = load_matrix(path)
            yield path.name, (offsets, cols, shape)
        for size in args.synthetic:
            yield f"synthetic-{size}-degree-{args.degree}", long_row_fixture(size, args.degree)

    for name, (offsets, cols, shape) in fixtures():
        cpu = make_attention_window_plan(offsets, cols, shape, minimum=args.minimum,
                                         adaptive_keys=True, compact_keys=True)
        plan = cpu.to("cuda")
        longest = offsets.diff().topk(min(8, shape[0])).indices
        samples = {seed: choose_rows(offsets, cols, seed, required_rows=longest) for seed in args.seeds}
        for width, value_width, seed, mixed in product(args.widths, args.value_widths, args.seeds, dispatch):
            rows = record_condition(plan, samples[seed], width, value_width, seed, mixed, args, rng)
            records.extend(dict(matrix=name, **row) for row in rows)
            if rows:
                print(name, width, value_width, seed, mixed,
                      {r["mode"]: (round(r["first_call_ms"], 3), round(r["graph_us"], 3)) for r in rows}, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
