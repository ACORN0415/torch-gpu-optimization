"""Compare batched and packed Q/K GEMM producers feeding CSR SDDMM."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median

import torch
import triton

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import DTYPES, profile_graph
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_producer_bench import (
    GEOMETRIES, bind_pipeline, parity_error, peak_bytes, sample_ids,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_tile_tail_bench import check_output, wide_reference
from torch_gpu_optimization.sparse.sddmm.sparse_qk_projection import bind_project_qk, prepare_qk_projection, project_qk
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import bind_sampled_dot_hybrid, make_hybrid_plan
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def measure_pack(weights, alignment):
    projection = prepare_qk_projection(*weights, alignment=alignment)
    samples = []
    for _ in range(7):
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        projection = prepare_qk_projection(*weights, alignment=alignment)
        stop.record()
        stop.synchronize()
        samples.append(start.elapsed_time(stop) * 1000)
    return projection, median(samples)


def make_producers(rows, width, reduction, dtype, seed, family, alignment):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    shape = (2, rows, reduction) if family == "independent" else (rows, reduction)
    inputs = torch.randn(shape, dtype=dtype, device="cuda", generator=rng)
    weights = torch.randn((2, reduction, width), dtype=dtype, device="cuda", generator=rng)
    weights *= reduction ** -0.5
    values = inputs if family == "independent" else (inputs, inputs)
    batch_inputs = inputs if family == "independent" else inputs.unsqueeze(0).expand(2, -1, -1)
    producers = {}
    weight_bytes = weights.untyped_storage().nbytes()
    for align in (1, alignment):
        pitch = triton.cdiv(width, align) * align
        features = torch.empty((2, rows, pitch), dtype=dtype, device="cuda")[:, :, :width]
        features_bytes = features.untyped_storage().nbytes()
        writers = tuple(partial(torch.mm, x, w, out=y) for x, w, y in zip(values, weights, features))
        producers["two", align] = writers, tuple(features), features_bytes, weight_bytes, 0.0
        batch = (partial(torch.bmm, batch_inputs, weights, out=features),)
        producers["batch", align] = batch, tuple(features), features_bytes, weight_bytes, 0.0
        if family == "shared":
            projection, prep_us = measure_pack(weights, align)
            out = torch.empty((rows, 2 * projection.block_width), dtype=dtype, device="cuda")
            run, views = bind_project_qk(inputs, projection, out=out)
            if align == alignment:
                for actual, expected in zip(run(), project_qk(inputs, projection)):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            producers["fused", align] = ((run,), views, out.untyped_storage().nbytes(),
                                          projection.weight.untyped_storage().nbytes(), prep_us)
    return inputs, producers


def producer_reference(writers, features, rows, cols):
    for run in writers:
        run()
    return wide_reference(*features, rows, cols)


def experiment(plan, sample, width, reduction, dtype, seed, family, args, rng):
    inputs, producers = make_producers(plan.shape[0], width, reduction, dtype, seed, family, args.alignment)
    out = torch.empty(plan.nnz, dtype=torch.float32, device="cuda")
    selected, rows, cols = sample
    baseline, _ = producer_reference(*producers["two", 1][:2], rows, cols)
    methods = {}
    for (mode, align), (writers, features, *_) in producers.items():
        for edges, warps in GEOMETRIES:
            label = mode, align, edges, warps
            consumer = bind_sampled_dot_hybrid(*features, plan, out=out, fuse_tile_tail=True,
                                               tail_split_features=True, tail_fuse_queues=True,
                                               tail_edges_per_program=edges, tail_num_warps=warps)
            methods[label] = bind_pipeline(writers, consumer)
    graphs, errors = {}, {}
    limit = 16.0 if width >= 256 else 8.0
    for label, method in methods.items():
        mode, align, edges, warps = label
        if args.profile and args.profile != f"{mode}-a{align}-e{edges}w{warps}":
            continue
        out.fill_(float("nan"))
        method()
        assert torch.isfinite(out).all().item(), f"Incomplete output in {label}"
        features = producers[mode, align][1]
        expected, magnitudes = wide_reference(*features, rows, cols)
        _, error = check_output(out[selected], expected, magnitudes, max_scaled_error=limit)
        relative, absolute = parity_error(out[selected], baseline)
        errors[label] = relative, absolute, error, peak_bytes(method)
        graphs[label] = capture(partial(repeat, method, 32))[0]
    if args.profile:
        if not graphs:
            raise ValueError("Profile path is not available in this projection family")
        profile_graph(next(iter(graphs.values())))
        return []

    if family == "independent":
        inputs[0].mul_(-2)
        inputs[1].mul_(2)
    else:
        inputs.mul_(-2)
    replay_ref = {key: producer_reference(*config[:2], rows, cols) for key, config in producers.items()}
    replay_error = {}
    for label, graph in graphs.items():
        for _, features, *_ in producers.values():
            for feature in features:
                feature.fill_(float("nan"))
        out.fill_(float("nan"))
        graph.replay()
        assert torch.isfinite(out).all().item(), f"Incomplete replay in {label}"
        _, replay_error[label] = check_output(out[selected], *replay_ref[label[:2]], max_scaled_error=limit)

    order = list(graphs)
    samples = {key: [] for key in order}
    for _ in range(9):
        rng.shuffle(order)
        for key in order:
            samples[key].append(timed_replay(graphs[key], 32))
    records = []
    for label, timing in samples.items():
        mode, align, edges, warps = label
        _, features, feature_bytes, weight_bytes, pack_us = producers[mode, align]
        rel, absolute, scaled, peak = errors[label]
        records.append(dict(family=family, method=mode, alignment=align, edges=edges, warps=warps,
                            width=width, reduction=reduction, dtype=str(dtype).split(".")[-1], seed=seed,
                            minimum=args.minimum, nnz=plan.nnz, tiles=len(plan.blocks), sample_count=selected.numel(),
                            pitch=features[0].stride(0), key_storage_offset=features[1].storage_offset(),
                            input_bytes=inputs.untyped_storage().nbytes(),
                            feature_bytes=feature_bytes, weight_bytes=weight_bytes, packed_prepare_us=pack_us,
                            incremental_peak_bytes=peak, nrmse_vs_two=rel, max_abs_vs_two=absolute,
                            scaled_error=scaled, replay_scaled_error=replay_error[label],
                            graph_us=median(timing), rounds_us=" ".join(f"{sample:.5f}" for sample in timing)))
    return records


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=(79, 127, 257))
    parser.add_argument("--reductions", type=int, nargs="+", default=(128, 192, 512))
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=("bf16",))
    parser.add_argument("--seeds", type=int, nargs="+", default=(43, 83))
    parser.add_argument("--families", choices=("independent", "shared"), nargs="+", default=("independent", "shared"))
    parser.add_argument("--alignment", type=int, choices=(16, 32), default=16)
    parser.add_argument("--minimum", type=int, default=64)
    result = parser.add_mutually_exclusive_group(required=True)
    result.add_argument("--out", type=Path)
    result.add_argument("--profile", help="e.g. fused-a16-e8w4")
    args = parser.parse_args()
    if min(args.widths) < 1 or max(args.widths) > 1024 or min(args.reductions) < 1:
        parser.error("expected widths from 1 through 1024 and positive reduction sizes")
    if args.profile and any(len(values) != 1 for values in
                            (args.matrices, args.widths, args.reductions, args.dtypes, args.seeds, args.families)):
        parser.error("profiling requires one condition")
    torch.set_num_threads(2)
    rng = random.Random(59)
    data = []
    for path in args.matrices:
        offsets, cols, _, shape = load_matrix(path)
        if shape[0] != shape[1] or not cols.numel():
            parser.error("projection comparison uses nonempty square CSR masks")
        plan = make_hybrid_plan(offsets, cols, shape, minimum=args.minimum, panel_columns=True,
                                column_bitmap=True, tail_order="csr", compact_tail=True,
                                tail_row_segment_size=16, tail_row_min_run=8, compact_segment_destinations=True).to("cuda")
        samples = {seed: sample_ids(offsets, cols, seed) for seed in args.seeds}
        for width, reduction, dtype, seed, family in product(
            args.widths, args.reductions, args.dtypes, args.seeds, args.families,
        ):
            records = experiment(plan, samples[seed], width, reduction, DTYPES[dtype], seed, family, args, rng)
            data.extend(dict(matrix=path.name, **record) for record in records)
            if records:
                print(path.name, width, reduction, dtype, seed, family,
                      {f"{r['method']}-a{r['alignment']}-e{r['edges']}w{r['warps']}": round(r["graph_us"], 3)
                       for r in records}, flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
