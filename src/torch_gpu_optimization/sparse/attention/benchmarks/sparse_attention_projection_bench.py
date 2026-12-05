"""Benchmark packed Q/K projection feeding CSR attention with and without copies."""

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
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_producer_bench import parity_error, peak_bytes
from torch_gpu_optimization.sparse.sddmm.sparse_qk_projection import bind_project_qk, prepare_qk_projection
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


MODES = ("separate", "packed-copy", "packed-direct")


def choose_rows(offsets, cols, seed):
    selected = torch.randperm(len(offsets) - 1, generator=torch.Generator().manual_seed(seed))[:64].sort().values
    lengths = offsets.diff()[selected].long()
    starts = offsets[selected].repeat_interleave(lengths)
    sampled = torch.arange(int(lengths.sum())) + starts - (lengths.cumsum(0) - lengths).repeat_interleave(lengths)
    return selected.cuda(), lengths.cuda(), cols[sampled].long().cuda()


def benchmark(plan, sample, width, value_width, seed, args, order_rng):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    rows, keys = plan.shape

    def features(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)

    source = features(rows, args.reduction)
    values = features(keys, value_width)
    qw, kw = (features(args.reduction, width) * args.reduction ** -.5 for _ in range(2))
    packed = prepare_qk_projection(qw, kw, alignment=args.alignment)
    projection_out = torch.empty((rows, 2 * packed.block_width), device="cuda", dtype=source.dtype)
    project, (q_view, k_view) = bind_project_qk(source, packed, out=projection_out)
    q = torch.empty((rows, width), device="cuda", dtype=source.dtype)
    k = torch.empty_like(q)
    packed_bytes = projection_out.untyped_storage().nbytes()
    copy_bytes = q.nbytes + k.nbytes
    selected, lengths, cols = sample

    def separate():
        torch.mm(source, qw, out=q)
        torch.mm(source, kw, out=k)
        return q, k

    def copied():
        project()
        q.copy_(q_view)
        k.copy_(k_view)
        return q, k

    producers = {"separate": separate, "packed-copy": copied, "packed-direct": project}

    def expected(producer):
        query, key = producer()
        return reference(query[selected], key, values, lengths, cols)[1]

    refs = {mode: expected(producer) for mode, producer in producers.items()}
    graphs, outputs, meta = {}, {}, {}
    for mode, tile, mixed in product(MODES, args.qk_tiles, (False, True)):
        name = f"{mode}-k{tile}-{'mixed' if mixed else 'split'}"
        if args.profile and args.profile != name:
            continue

        def run(producer=producers[mode], qk_tile=tile, single_launch=mixed):
            query, key = producer()
            return sampled_csr_attention_hybrid(query, key, values, plan,
                                                 qk_tile=qk_tile, single_launch=single_launch)

        actual = run()
        assert torch.isfinite(actual).all().item()
        torch.testing.assert_close(actual[selected], refs[mode], atol=1e-4, rtol=5e-5)
        relative, absolute = parity_error(actual[selected], refs["separate"].double())
        meta[name] = mode, tile, mixed, relative, absolute, peak_bytes(run)
        graphs[name], outputs[name] = capture(partial(repeat, run, 32))
    if args.profile:
        if args.profile not in graphs:
            raise ValueError("Unknown profile route for the requested tile set")
        profile_graph(graphs[args.profile])
        return []

    source.mul_(-0.5)
    values.mul_(0.5)
    replay_refs = {mode: expected(producer) for mode, producer in producers.items()}
    for name, graph in graphs.items():
        for tensor in (q, k, projection_out, outputs[name]):
            tensor.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(outputs[name]).all().item()
        torch.testing.assert_close(outputs[name][selected], replay_refs[meta[name][0]], atol=1e-4, rtol=5e-5)
    order = list(graphs)
    samples = {name: [] for name in order}
    for _ in range(9):
        order_rng.shuffle(order)
        for name in order:
            samples[name].append(timed_replay(graphs[name], 32))
    records = []
    for name, timings in samples.items():
        mode, tile, mixed, relative, absolute, peak = meta[name]
        records.append(dict(width=width, value_width=value_width, seed=seed, reduction=args.reduction,
                            minimum=args.minimum, alignment=args.alignment, mode=mode, method=name,
                            qk_tile=tile, single_launch_requested=mixed,
                            window_edges=plan.covered_edges, simt_edges=plan.remaining.numel(),
                            window_count=plan.starts.numel(), sample_rows=selected.numel(),
                            feature_bytes=copy_bytes if mode == "separate" else packed_bytes,
                            staging_bytes=copy_bytes if mode == "packed-copy" else 0,
                            incremental_peak_bytes=peak, nrmse_vs_separate=relative,
                            max_abs_vs_separate=absolute, graph_us=median(timings),
                            rounds_us=" ".join(f"{sample:.5f}" for sample in timings)))
    return records


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=(79, 127))
    parser.add_argument("--value-widths", type=int, nargs="+", default=(64,))
    parser.add_argument("--seeds", type=int, nargs="+", default=(57, 83))
    parser.add_argument("--qk-tiles", type=int, choices=(16, 32, 64), nargs="+", default=(16, 32, 64))
    parser.add_argument("--reduction", type=int, default=192)
    parser.add_argument("--alignment", type=int, choices=(16, 32), default=16)
    parser.add_argument("--minimum", type=int, default=128)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path)
    dest.add_argument("--profile")
    args = parser.parse_args()
    widths = args.widths + list(args.value_widths)
    if min(widths) < 1 or max(widths) > 128 or args.reduction < 1:
        parser.error("expected feature widths in [1, 128] and positive reduction size")
    if args.profile and any(len(v) != 1 for v in (args.matrices, args.widths, args.value_widths, args.seeds)):
        parser.error("profiling requires one condition")
    torch.set_num_threads(2)
    order_rng = random.Random(19)
    records = []
    for path in args.matrices:
        offsets, cols, _, shape = load_matrix(path)
        if shape[0] != shape[1] or not cols.numel():
            parser.error("shared Q/K input requires a nonempty square CSR mask")
        cpu = make_attention_window_plan(offsets, cols, shape, minimum=args.minimum,
                                         adaptive_keys=True, compact_keys=True)
        plan = cpu.to("cuda")
        samples = {seed: choose_rows(offsets, cols, seed) for seed in args.seeds}
        for width, value_width, seed in product(args.widths, args.value_widths, args.seeds):
            rows = benchmark(plan, samples[seed], width, value_width, seed, args, order_rng)
            records.extend(dict(matrix=path.name, **row) for row in rows)
            if rows:
                print(path.name, width, value_width, seed,
                      {r["method"]: round(r["graph_us"], 3) for r in rows}, flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
