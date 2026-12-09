"""Compare packed QKV layouts through projection and CSR attention."""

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
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_qkv_layout_bench import bind, round_up
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


CALLS = 32
QK_WIDTH = 33
REDUCTION = 192
LAYOUTS = ("compact", "all-16", "v-16", "matched-unaligned", "matched-copy")
SCHEDULES = {
    "mixed-w4": dict(remainder_warps=4),
    "v-tiles-w2": dict(remainder_warps=2, split_window_values=True),
    "v-tiles-w4": dict(remainder_warps=4, split_window_values=True),
    "keys64-w4": dict(remainder_warps=4, mixed_key_tile_limit=64),
}
KERNEL_TOLERANCE = dict(atol=4e-5, rtol=5e-5)
PROJECTION_TOLERANCE = dict(atol=0.005, rtol=0.01)


def measure(path, width, seed, profile):
    offsets, columns, _, shape = load_matrix(path)
    if shape[0] != shape[1] or not columns.numel():
        raise ValueError("Shared QKV projection needs a nonempty square matrix")
    plan = make_attention_window_plan(offsets, columns, shape, minimum=128, key_tile=128,
                                      adaptive_keys=True, compact_keys=True).to("cuda", packed=True)
    selected, lengths, keys = choose_rows(
        offsets, columns, seed, required_rows=offsets.diff().topk(min(shape[0], 8)).indices,
    )
    generator = torch.Generator(device="cuda").manual_seed(seed)
    source = torch.randn((shape[0], REDUCTION), device="cuda", dtype=torch.bfloat16, generator=generator)
    weights = tuple(torch.randn((REDUCTION, n), device="cuda", dtype=torch.bfloat16, generator=generator)
                    * REDUCTION ** -0.5 for n in (QK_WIDTH, QK_WIDTH, width))
    output = torch.empty((shape[0], width), device="cuda", dtype=torch.float32)

    def independent_reference():
        q, k, v = ((source.double() @ weight.double()).bfloat16() for weight in weights)
        return reference(q[selected], k, v, lengths, keys)[1]

    v_aligned = bind(source, weights, 1, 16, value_alignment=16)
    v_unaligned = bind(source, weights, 1, 16, minimum_pitch=v_aligned[1].shape[1])
    layouts = {
        "compact": bind(source, weights, 1, 1),
        "all-16": bind(source, weights, 16, 16),
        "v-16": v_aligned,
        "matched-unaligned": v_unaligned,
        "matched-copy": v_unaligned,
    }
    copy_buffer = source.new_empty((shape[0], round_up(width, 16)))
    copied = copy_buffer[:, :width]
    independent = independent_reference()
    graphs, metadata, checks = {}, {}, {}
    for layout, (project, buffer, starts) in layouts.items():
        if profile and layout != profile[0]:
            continue
        q, k, v = project()

        def features(q=q, k=k, v=v, layout=layout):
            return (q, k, copied.copy_(v)) if layout == "matched-copy" else (q, k, v)

        attention = partial(sampled_csr_attention_hybrid, plan=plan, single_launch=True,
                            remainder_schedule="online", short_qk_tile=32, out=output)
        expected = attention(*features(), **SCHEDULES["mixed-w4"]).clone()
        exact = reference(q[selected], k, v, lengths, keys)[1]
        torch.testing.assert_close(expected[selected], exact, **KERNEL_TOLERANCE)
        torch.testing.assert_close(exact, independent, **PROJECTION_TOLERANCE)
        if not profile:
            graphs[("projection", layout, "")] = capture(partial(repeat, project, CALLS))[0]

        for schedule, options in SCHEDULES.items():
            if profile and schedule != profile[1]:
                continue
            consume = partial(attention, **options)

            def run(project=project, consume=consume, features=features):
                project()
                return consume(*features())

            output.fill_(float("nan"))
            assert run() is output
            torch.testing.assert_close(output, expected, **KERNEL_TOLERANCE)
            graph, _ = capture(partial(repeat, run, CALLS))
            if profile:
                profile_graph(graph)
                return []
            graphs["pipeline", layout, schedule] = graph
            checks[layout, schedule] = (graph, project, buffer, consume, features)
            is_copy = layout == "matched-copy"
            metadata[layout, schedule] = dict(matrix=path.name, width=width, seed=seed,
                                              rows=shape[0], window_edges=plan.covered_edges,
                                              layout=layout, schedule=schedule, qk_width=QK_WIDTH,
                                              source_width=REDUCTION, pitch=buffer.shape[1],
                                              key_offset=starts[1], projected_v_offset=starts[2],
                                              v_pitch=copied.stride(0) if is_copy else v.stride(0),
                                              v_offset=0 if is_copy else starts[2],
                                              qkv_bytes=buffer.nbytes, weight_bytes=REDUCTION * buffer.shape[1] * 2,
                                              copy_bytes=copy_buffer.nbytes if is_copy else 0)

    source.mul_(-0.5)
    independent = independent_reference()
    for (layout, schedule), (graph, project, buffer, consume, features) in checks.items():
        q, k, v = project()
        exact = reference(q[selected], k, v, lengths, keys)[1]
        expected = consume(*features()).clone()
        buffer.fill_(float("nan"))
        output.fill_(float("nan"))
        if layout == "matched-copy":
            copied.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, expected, **KERNEL_TOLERANCE)
        torch.testing.assert_close(output[selected], exact, **KERNEL_TOLERANCE)
        torch.testing.assert_close(exact, independent, **PROJECTION_TOLERANCE)

    order = list(graphs)
    rng = random.Random(seed)
    timings = {name: [] for name in order}
    for _ in range(9):
        rng.shuffle(order)
        for name in order:
            timings[name].append(timed_replay(graphs[name], CALLS))
    for (layout, schedule), data in metadata.items():
        for metric, mode in (("projection", ""), ("pipeline", schedule)):
            samples = timings[metric, layout, mode]
            data[f"{metric}_us"] = round(median(samples), 5)
            data[f"{metric}_samples_us"] = " ".join(f"{sample:.5f}" for sample in samples)
    print(path.name, width, seed, {f"{layout}/{schedule}": round(data["pipeline_us"], 2)
                                 for (layout, schedule), data in metadata.items()}, flush=True)
    return list(metadata.values())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=(65, 81))
    parser.add_argument("--seeds", type=int, nargs="+", default=(57, 83, 109))
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile", choices=[f"{layout}:{schedule}"
                                                    for layout, schedule in product(LAYOUTS, SCHEDULES)])
    args = parser.parse_args()
    if any(not 1 <= width <= 128 for width in args.widths):
        parser.error("V widths must be between 1 and 128")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if args.profile:
        if any(len(items) != 1 for items in (args.matrices, args.widths, args.seeds)):
            parser.error("Profiling requires one fixture, width and seed")
        measure(args.matrices[0], args.widths[0], args.seeds[0], tuple(args.profile.split(":")))
        return
    with args.out.open("w", newline="") as stream:
        writer = None
        for path, width, seed in product(args.matrices, args.widths, args.seeds):
            rows = measure(path, width, seed, None)
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()


if __name__ == "__main__":
    main()
