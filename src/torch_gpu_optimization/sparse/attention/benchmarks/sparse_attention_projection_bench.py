"""Benchmark packed projection feeding CSR attention with and without copies."""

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
QKV_MODES = ("separate-qkv", "packed-qkv-copy", "packed-qkv-copy-v", "packed-qkv-direct")


def mixed_fixture(size, window_keys=32):
    """Alternate dense 16-row windows and irregular SIMT rows."""
    lengths, columns = [], []
    for row in range(size):
        if row // 16 % 2 == 0:
            keys = (torch.arange(window_keys, dtype=torch.int32)
                    + ((row // 16) * window_keys) % (size - window_keys + 1))
        else:
            keys = ((row * 5 + torch.arange(row % 7, dtype=torch.int32) * 17) % size).unique()
        lengths.append(keys.numel())
        columns.append(keys)
    offsets = torch.tensor((0, *lengths), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return offsets, torch.cat(columns), (size, size)


def choose_rows(offsets, cols, seed, *, required_rows=None):
    selected = torch.randperm(len(offsets) - 1, generator=torch.Generator().manual_seed(seed))[:64].sort().values
    if required_rows is not None:
        selected = torch.cat((selected, required_rows)).unique()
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
    if not args.project_values:
        values = features(keys, value_width)
    qw, kw = (features(args.reduction, width) * args.reduction ** -.5 for _ in range(2))
    packed = prepare_qk_projection(qw, kw, alignment=args.alignment)
    q = torch.empty((rows, width), device="cuda", dtype=source.dtype)
    k = torch.empty_like(q)
    copy_bytes = q.nbytes + k.nbytes
    selected, lengths, cols = sample

    def separate():
        torch.mm(source, qw, out=q)
        torch.mm(source, kw, out=k)
        return q, k

    if args.project_values:
        vw = features(args.reduction, value_width) * args.reduction ** -.5
        v = source.new_empty((keys, value_width))
        qk_width = packed.weight.shape[1]
        v_padded = (value_width + args.alignment - 1) // args.alignment * args.alignment
        weights = packed.weight.new_zeros((args.reduction, qk_width + v_padded))
        weights[:, :qk_width].copy_(packed.weight)
        weights[:, qk_width:qk_width + value_width].copy_(vw)
        projection_out = source.new_empty((rows, qk_width + v_padded))
        q_view = projection_out[:, :width]
        k_view = projection_out[:, packed.block_width:packed.block_width + width]
        v_view = projection_out[:, qk_width:qk_width + value_width]
        packed_bytes = projection_out.nbytes
        copy_bytes += v.nbytes

        def separate_qkv():
            separate()
            torch.mm(source, vw, out=v)
            return q, k, v

        def packed_qkv():
            torch.mm(source, weights, out=projection_out)
            return q_view, k_view, v_view

        def copied_qkv():
            packed_qkv()
            q.copy_(q_view)
            k.copy_(k_view)
            v.copy_(v_view)
            return q, k, v

        def copied_v():
            packed_qkv()
            v.copy_(v_view)
            return q_view, k_view, v

        def check_projection():
            unpacked = separate_qkv()
            packed_features = packed_qkv()
            for expected_feature, feature in zip(unpacked, packed_features):
                torch.testing.assert_close(feature.float(), expected_feature.float(), atol=0.02, rtol=0.01)

        modes = QKV_MODES
        producers = dict(zip(modes, (separate_qkv, copied_qkv, copied_v, packed_qkv)))
        staging_bytes = {modes[1]: copy_bytes, modes[2]: v.nbytes}
        check_projection()
        projection_tensors = (q, k, v, projection_out)
    else:
        projection_out = source.new_empty((rows, 2 * packed.block_width))
        project, (q_view, k_view) = bind_project_qk(source, packed, out=projection_out)
        packed_bytes = projection_out.nbytes

        def copied():
            project()
            q.copy_(q_view)
            k.copy_(k_view)
            return q, k

        modes = MODES
        producers = {name: (lambda producer=producer: (*producer(), values))
                     for name, producer in zip(modes, (separate, copied, project))}
        projection_tensors = (q, k, projection_out)
        staging_bytes = {modes[1]: copy_bytes}

    def expected(producer):
        query, key, val = producer()
        return reference(query[selected], key, val, lengths, cols)[1]

    refs = {mode: expected(producer) for mode, producer in producers.items()}
    graphs, outputs, meta = {}, {}, {}
    for mode, tile, mixed in product(modes, args.qk_tiles, (False, True)):
        name = f"{mode}-k{tile}-{'mixed' if mixed else 'split'}"
        if args.profile and args.profile != name:
            continue

        def run(producer=producers[mode], qk_tile=tile, single_launch=mixed):
            query, key, val = producer()
            return sampled_csr_attention_hybrid(query, key, val, plan,
                                                 qk_tile=qk_tile, single_launch=single_launch)

        actual = run()
        assert torch.isfinite(actual).all().item()
        torch.testing.assert_close(actual[selected], refs[mode], atol=1e-4, rtol=5e-5)
        relative, absolute = parity_error(actual[selected], refs[modes[0]].double())
        meta[name] = mode, tile, mixed, relative, absolute, peak_bytes(run)
        graphs[name], outputs[name] = capture(partial(repeat, run, 32))
    if args.profile:
        if args.profile not in graphs:
            raise ValueError("Unknown profile route for the requested tile set")
        profile_graph(graphs[args.profile])
        return []

    source.mul_(-0.5)
    if args.project_values:
        check_projection()
    else:
        values.mul_(0.5)
    replay_refs = {mode: expected(producer) for mode, producer in producers.items()}
    for name, graph in graphs.items():
        for tensor in (*projection_tensors, outputs[name]):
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
                            feature_bytes=copy_bytes if mode == modes[0] else packed_bytes,
                            staging_bytes=staging_bytes.get(mode, 0),
                            incremental_peak_bytes=peak, nrmse_vs_separate=relative,
                            max_abs_vs_separate=absolute, graph_us=median(timings),
                            rounds_us=" ".join(f"{sample:.5f}" for sample in timings)))
    return records


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", default=())
    parser.add_argument("--synthetic", type=int, nargs="+", default=(), metavar="SIZE")
    parser.add_argument("--widths", type=int, nargs="+", default=(79, 127))
    parser.add_argument("--value-widths", type=int, nargs="+", default=(64,))
    parser.add_argument("--seeds", type=int, nargs="+", default=(57, 83))
    parser.add_argument("--qk-tiles", type=int, choices=(16, 32, 64), nargs="+", default=(16, 32, 64))
    parser.add_argument("--project-values", action="store_true", help="Project Q, K and V from the same input")
    parser.add_argument("--reduction", type=int, default=192)
    parser.add_argument("--alignment", type=int, choices=(16, 32), default=16)
    parser.add_argument("--minimum", type=int, default=128)
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--out", type=Path)
    dest.add_argument("--profile")
    args = parser.parse_args()
    widths = (*args.widths, *args.value_widths)
    if (not args.matrices and not args.synthetic) or any(size < 128 for size in args.synthetic):
        parser.error("choose matrix files or synthetic sizes of at least 128")
    if min(widths) < 1 or max(widths) > 128 or args.reduction < 1:
        parser.error("expected feature widths in [1, 128] and positive reduction size")
    fixture_count = len(args.matrices) + len(args.synthetic)
    if args.profile and (fixture_count != 1 or any(len(v) != 1 for v in (args.widths, args.value_widths, args.seeds))):
        parser.error("profiling requires one condition")
    torch.set_num_threads(2)
    order_rng = random.Random(19)
    records = []
    def fixtures():
        for path in args.matrices:
            offsets, cols, _, shape = load_matrix(path)
            yield path.name, (offsets, cols, shape)
        for size in args.synthetic:
            yield f"synthetic-{size}", mixed_fixture(size)

    for name, (offsets, cols, shape) in fixtures():
        if shape[0] != shape[1] or not cols.numel():
            parser.error("Shared projection input requires a nonempty square CSR mask")
        cpu = make_attention_window_plan(offsets, cols, shape, minimum=args.minimum,
                                         adaptive_keys=True, compact_keys=True)
        plan = cpu.to("cuda")
        samples = {seed: choose_rows(offsets, cols, seed) for seed in args.seeds}
        for width, value_width, seed in product(args.widths, args.value_widths, args.seeds):
            rows = benchmark(plan, samples[seed], width, value_width, seed, args, order_rng)
            records.extend(dict(matrix=name, **row) for row in rows)
            if rows:
                print(name, width, value_width, seed,
                      {r["method"]: round(r["graph_us"], 3) for r in rows}, flush=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
