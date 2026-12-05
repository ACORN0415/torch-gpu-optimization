"""Compare masking every QK tile with masking only the final partial tile."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows, mixed_fixture
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def experiment(plan, sample, width, tile, seed, mixed, output_dtype, args, rng):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    pitch = (width + 15) // 16 * 16
    data = torch.randn((args.size, 2 * pitch), device="cuda", dtype=torch.bfloat16, generator=generator)
    q, k = data[:, :width], data[:, pitch:pitch + width]
    v = torch.randn((args.size, args.value_width), device="cuda", dtype=q.dtype, generator=generator)
    sampled_rows, degrees, cols = sample
    fn = partial(sampled_csr_attention_hybrid, q, k, v, plan, qk_tile=tile, single_launch=mixed,
                 output_dtype=output_dtype)
    calls = {"base": fn, "peel": partial(fn, peel_qk=True)}
    bits = torch.int32 if output_dtype == torch.float32 else torch.int16
    rtol = 3e-5 if output_dtype == torch.float32 else 0.009

    def check(actual, baseline, expected):
        torch.testing.assert_close(actual.view(bits), baseline.view(bits), rtol=0, atol=0)
        torch.testing.assert_close(actual[sampled_rows], expected, rtol=rtol, atol=1e-4)

    expected = reference(q[sampled_rows], k, v, degrees, cols)[1].to(output_dtype)
    baseline = fn()
    graphs, outputs = {}, {}
    for label, run in calls.items():
        if args.profile and label != args.profile:
            continue
        check(run(), baseline, expected)
        graphs[label], outputs[label] = capture(partial(repeat, run, 32))
    if args.profile:
        profile_graph(graphs[args.profile])
        return []

    q.neg_()
    k.mul_(0.5)
    expected = reference(q[sampled_rows], k, v, degrees, cols)[1].to(output_dtype)
    baseline = fn()
    for label, graph in graphs.items():
        outputs[label].fill_(float("nan"))
        graph.replay()
        check(outputs[label], baseline, expected)

    order = list(graphs)
    samples = {label: [] for label in order}
    for _ in range(11):
        rng.shuffle(order)
        for label in order:
            samples[label].append(timed_replay(graphs[label], 32))
    return [
        dict(size=args.size, key_tile=args.key_tile, window_keys=args.window_keys, width=width,
             value_width=args.value_width, output_dtype=args.output_dtype, tile=tile, seed=seed,
             mixed=mixed, row_stride=q.stride(0), window_edges=plan.covered_edges,
             simt_edges=plan.remaining.numel(), mode=name, graph_us=median(times),
             samples_us=" ".join(f"{sample:.5f}" for sample in times))
        for name, times in samples.items()
    ]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--key-tile", type=int, choices=(32, 64, 128), default=32)
    parser.add_argument("--window-keys", type=int)
    parser.add_argument("--widths", type=int, nargs="+", default=(33, 79, 127))
    parser.add_argument("--value-width", type=int, default=64)
    parser.add_argument("--output-dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--tiles", type=int, choices=(16, 32, 64), nargs="+", default=(16, 32, 64))
    parser.add_argument("--seeds", type=int, nargs="+", default=(57, 83))
    parser.add_argument("--dispatch", choices=("both", "mixed", "split"), default="both")
    result = parser.add_mutually_exclusive_group(required=True)
    result.add_argument("--profile", choices=("base", "peel"))
    result.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.window_keys = args.key_tile if args.window_keys is None else args.window_keys
    if (args.size < 128 or not 8 <= args.window_keys <= args.key_tile
            or min(args.widths) < 1 or max(args.widths) > 128 or not 1 <= args.value_width <= 128):
        parser.error("choose a square size of at least 128, valid window keys, and feature widths in [1, 128]")
    dispatch = (False, True) if args.dispatch == "both" else (args.dispatch == "mixed",)
    if args.profile and any(len(values) != 1 for values in (args.widths, args.tiles, args.seeds, dispatch)):
        parser.error("profiling requires one width, tile, seed and dispatch")
    torch.set_num_threads(2)
    rng = random.Random(12)
    dtype = torch.float32 if args.output_dtype == "fp32" else torch.bfloat16
    offsets, cols, shape = mixed_fixture(args.size, args.window_keys)
    plan = make_attention_window_plan(offsets, cols, shape, key_tile=args.key_tile,
                                     adaptive_keys=True, compact_keys=True).to("cuda")
    samples = {seed: choose_rows(offsets, cols, seed) for seed in args.seeds}
    records = []
    for width, tile, seed, mixed in product(args.widths, args.tiles, args.seeds, dispatch):
        rows = experiment(plan, samples[seed], width, tile, seed, mixed, dtype, args, rng)
        records.extend(rows)
        if rows:
            print(width, tile, seed, mixed, {r["mode"]: round(r["graph_us"], 3) for r in rows}, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
