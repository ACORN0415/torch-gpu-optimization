"""Compare pitched and contiguous RHS storage on the same edge-grid SpMM."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench import profile_graph
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import timed_eager
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm_edge_grid import edge_grid_csr_spmm, make_edge_grid_spmm_rows
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


CALLS = 32
ROUNDS = 9
MODES = ("contiguous", "pitch4", "pitch8", "copy4")


def measure(fixture, block, width, seed, dtype, profile, tile1_control):
    offsets, columns, _, shape = fixture
    plan = make_edge_grid_spmm_rows(offsets, block=block, compress_empty_rows=True, skip_split_edges=True).to("cuda")
    offsets, columns = offsets.cuda(), columns.cuda()
    generator = torch.Generator(device="cuda").manual_seed(seed)
    compact = torch.randn((shape[1], width), device="cuda", dtype=dtype, generator=generator).mul_(0.25)
    values = torch.randn(columns.shape, device="cuda", dtype=dtype, generator=generator).mul_(0.25)
    backing = {pitch: torch.full((shape[1], pitch), float("nan"), dtype=dtype, device="cuda") for pitch in (4, 8)}
    pitched = {pitch: storage[:, :width].copy_(compact) for pitch, storage in backing.items()}
    out = torch.empty((shape[0], width), dtype=torch.float32, device="cuda")

    def apply(dense):
        return edge_grid_csr_spmm(offsets, columns, values, dense, plan, out=out, feature_tile=4)

    def copy_and_run():
        pitched[4].copy_(compact)
        return apply(pitched[4])

    inputs = {"contiguous": compact, "pitch4": pitched[4], "pitch8": pitched[8], "copy4": pitched[4]}
    runs = {name: partial(apply, dense) for name, dense in inputs.items()}
    runs["copy4"] = copy_and_run
    if tile1_control:
        inputs["tile1"] = compact
        runs["tile1"] = partial(edge_grid_csr_spmm, offsets, columns, values, compact, plan, out=out)
    if profile:
        runs = {profile: runs[profile]}
    csr = torch.sparse_csr_tensor(offsets, columns, values.double(), size=shape)
    expected = torch.sparse.mm(csr, compact.double())
    baseline = apply(compact).clone()
    errors = {}
    graphs = {}
    for name, run in runs.items():
        out.fill_(float("nan"))
        assert run() is out
        torch.testing.assert_close(out.double(), expected, atol=3e-5, rtol=3e-5)
        errors[name] = (out - baseline).abs().max().item()
        torch.testing.assert_close(out, baseline, atol=3e-5, rtol=3e-5)
        graphs[name], _ = capture(partial(repeat, run, CALLS))
    compact.neg_()
    for dense in pitched.values():
        dense.neg_()
    for name, graph in graphs.items():
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out.double(), -expected, atol=3e-5, rtol=3e-5)
        replayed = out.clone()
        torch.testing.assert_close(runs[name](), replayed, atol=0, rtol=0)
    if profile:
        profile_graph(graphs[profile])
        return []

    rng = random.Random(seed)
    order = list(runs)
    results = []
    for clock in ("graph", "eager"):
        timings = {name: [] for name in runs}
        for _ in range(ROUNDS):
            rng.shuffle(order)
            for name in order:
                elapsed = timed_replay(graphs[name], CALLS) if clock == "graph" else timed_eager(runs[name], CALLS)
                timings[name].append(elapsed)
        for name, samples in timings.items():
            dense = inputs[name]
            results.append(dict(block=block, width=width, seed=seed, mode=name, clock=clock,
                                stride=dense.stride(0), backing_bytes=dense.untyped_storage().nbytes(),
                                max_cross_error=errors[name], median_us=round(median(samples), 5),
                                samples_us=" ".join(f"{value:.5f}" for value in samples)))
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--blocks", nargs="+", type=int, choices=(128, 256), default=(128, 256))
    parser.add_argument("--widths", nargs="+", type=int, choices=(3, 4), default=(3, 4))
    parser.add_argument("--seeds", nargs="+", type=int, default=(1409, 1429, 1451))
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--tile1-control", action="store_true")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile", choices=MODES)
    args = parser.parse_args()
    if args.profile and any(len(items) != 1 for items in (args.matrices, args.blocks, args.widths, args.seeds)):
        parser.error("profiling requires one matrix, block size, width and seed")
    torch.set_num_threads(2)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    rows = []
    for path in args.matrices:
        fixture = load_matrix(path)
        for block, width, seed in product(args.blocks, args.widths, args.seeds):
            rows.extend(dict(matrix=path.name, dtype=args.dtype, **row)
                        for row in measure(fixture, block, width, seed, dtype, args.profile, args.tile1_control))
        print(path.name, "FP64 and changed-input replay checked", flush=True)
    if args.out:
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
