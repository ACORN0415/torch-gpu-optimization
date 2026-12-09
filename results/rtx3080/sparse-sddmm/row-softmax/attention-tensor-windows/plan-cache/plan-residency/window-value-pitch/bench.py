"""Compare compact and row-aligned copies of identical CSR attention values."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_long_row_bench import feed
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check import reference
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench import choose_rows
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_qkv_layout_bench import round_up
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import make_row_buckets, sampled_csr_attention
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


CALLS = 32
ROUTES = {
    "csr": {},
    "mixed": dict(single_launch=True),
    "mixed-v64": dict(single_launch=True, split_window_values=True),
    "mixed-keys64": dict(single_launch=True, mixed_key_tile_limit=64),
}


def measure(path, width, seed, profile):
    offsets, columns, _, shape = load_matrix(path)
    cpu = make_attention_window_plan(offsets, columns, shape, key_tile=128, minimum=128,
                                     adaptive_keys=True, compact_keys=True)
    plan = cpu.to("cuda", packed=True)
    q, k, v = feed(plan, 33, width, seed, False)
    backing = v.new_full((shape[1], round_up(width, 16)), float("nan"))
    aligned = backing[:, :width]
    copy_values = partial(aligned.copy_, v)
    copy_values()
    torch.testing.assert_close(aligned, v, atol=0, rtol=0)
    buckets = make_row_buckets(offsets).to("cuda")
    empty = torch.nonzero(offsets.diff() == 0).flatten().int().cuda()
    off, cols = offsets.cuda(), columns.cuda()
    output = torch.empty((shape[0], width), dtype=torch.float32, device="cuda")
    csr = partial(sampled_csr_attention, q, k, offsets=off, cols=cols, plan=buckets,
                  empty_rows=empty, rows_per_cta=4, pack_degree=32, block_v=64, online_edges=32,
                  block_qk=16, short_qk_tile=32, out=output)
    hybrid = partial(sampled_csr_attention_hybrid, q, k, plan=plan, remainder_schedule="online",
                     short_qk_tile=32, out=output)
    routes = {}
    for (route, options), warps, (layout, values) in product(ROUTES.items(), (2, 4),
                                                            (("compact", v), ("aligned", aligned))):
        if route != "csr" and not cpu.covered_edges:
            continue
        if route == "csr":
            run = partial(csr, values, num_warps=warps)
        else:
            run = partial(hybrid, values, remainder_warps=warps, **options)
        routes[route, warps, layout] = run

    if profile:
        route, warps, layout = profile
        run = routes[route, warps, layout]
        run()
        torch.cuda.synchronize()
        graph, _ = capture(partial(repeat, run, CALLS))
        profile_graph(graph)
        return []

    selected, lengths, keys = choose_rows(
        offsets, columns, seed, required_rows=offsets.diff().topk(min(shape[0], 8)).indices,
    )
    tolerance = dict(atol=4e-5, rtol=5e-5)
    expected = csr(v, num_warps=4).clone()
    torch.testing.assert_close(expected[selected], reference(q[selected], k, v, lengths, keys)[1], **tolerance)
    for run in routes.values():
        output.fill_(float("nan"))
        assert run() is output
        torch.testing.assert_close(output, expected, **tolerance)
    graphs = {name: capture(partial(repeat, run, CALLS))[0] for name, run in routes.items()}
    copy_graph, _ = capture(partial(repeat, copy_values, CALLS))
    q.neg_()
    v.mul_(0.5)
    copy_values()
    expected = csr(v, num_warps=4).clone()
    torch.testing.assert_close(expected[selected], reference(q[selected], k, v, lengths, keys)[1], **tolerance)
    for graph in graphs.values():
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, expected, **tolerance)
    names = list(graphs)
    rng = random.Random(seed)
    samples = {name: [] for name in names}
    copies = []
    for _ in range(9):
        rng.shuffle(names)
        for name in names:
            samples[name].append(timed_replay(graphs[name], CALLS))
        copies.append(timed_replay(copy_graph, CALLS))
    print(path.name, width, seed, round(median(copies), 2),
          {"/".join(map(str, key)): round(median(times), 2) for key, times in samples.items()}, flush=True)
    return [dict(matrix=path.name, value_width=width, seed=seed, route=route, warps=warps, layout=layout,
                 rows=shape[0], keys=shape[1], edges=columns.numel(), window_edges=cpu.covered_edges,
                 max_residual_degree=cpu.buckets.max_degree,
                 pitch=width if layout == "compact" else aligned.stride(0),
                 extra_value_bytes=0 if layout == "compact" else backing.nbytes - v.nbytes,
                 graph_us=round(median(times), 5), copy_us=round(median(copies), 5),
                 samples_us=" ".join(f"{sample:.5f}" for sample in times),
                 copy_samples_us=" ".join(f"{sample:.5f}" for sample in copies))
            for (route, warps, layout), times in samples.items()]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=(65, 81, 97))
    parser.add_argument("--seeds", type=int, nargs="+", default=(57, 83, 109))
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile", choices=[
        f"{route}:{warps}:{layout}"
        for route, warps, layout in product(ROUTES, (2, 4), ("compact", "aligned"))
    ])
    args = parser.parse_args()
    if any(not 1 <= width <= 128 or width % 16 == 0 for width in args.widths):
        parser.error("Choose V widths from 1 to 128 that change with 16-column alignment")
    torch.set_num_threads(2)
    if args.profile:
        if any(len(items) != 1 for items in (args.matrices, args.widths, args.seeds)):
            parser.error("Profiling requires one fixture, width and seed")
        route, warps, layout = args.profile.split(":")
        measure(args.matrices[0], args.widths[0], args.seeds[0], (route, int(warps), layout))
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
