"""Compare matched initialization or split-row loading for the ordered edge grid."""

import argparse
import csv
from functools import partial
from itertools import product
from pathlib import Path
import random
from time import perf_counter_ns

import torch

from bench import DTYPES, fixture
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_natural_bench import sample_case
from torch_gpu_optimization.sparse.spmm.sparse_spmm_edge_grid import (
    edge_grid_csr_spmm, make_edge_grid_spmm_rows,
)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", nargs="+", required=True)
    parser.add_argument("--widths", nargs="+", type=int, default=(1, 2, 4))
    parser.add_argument("--seeds", nargs="+", type=int, default=(431, 467, 503))
    parser.add_argument("--dtype", choices=DTYPES, default="bf16")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--compare", choices=("empty-bitmap", "split-edges", "feature-tiles"), default="empty-bitmap")
    parser.add_argument("--feature-tile", type=int, choices=(2, 4), default=4)
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--profile", choices=("list128", "auto128", "list256", "auto256",
                                                    "keep128", "skip128", "keep256", "skip256",
                                                    "col128", "fused128", "col256", "fused256"))
    args = parser.parse_args()
    if args.profile and any(len(items) != 1 for items in (args.fixtures, args.widths, args.seeds)):
        parser.error("profiling requires one fixture, width and seed")
    feature_experiment = args.compare == "feature-tiles"
    baseline_name, candidate_name = {
        "empty-bitmap": ("list", "auto"),
        "split-edges": ("keep", "skip"),
        "feature-tiles": ("col", "fused"),
    }[args.compare]
    if args.profile and not args.profile.startswith((baseline_name, candidate_name)):
        parser.error("profile method must match the requested comparison")

    torch.set_num_threads(2)
    records = []
    rng = random.Random(41107)
    for matrix in args.fixtures:
        host_offsets, host_columns, shape = fixture(matrix)
        offsets, columns = host_offsets.cuda(), host_columns.cuda()
        full_empty = (host_offsets.diff() == 0).nonzero(as_tuple=True)[0].int().cuda()
        layouts = {}
        for block in (128, 256):
            torch.cuda.synchronize()
            start = perf_counter_ns()
            auto = make_edge_grid_spmm_rows(host_offsets, block=block, compress_empty_rows=True,
                                           skip_split_edges=args.compare != "empty-bitmap").to(offsets.device)
            torch.cuda.synchronize()
            setup_us = (perf_counter_ns() - start) / 1000
            if feature_experiment:
                baseline = auto
            elif args.compare == "split-edges":
                starts = auto.chunk_starts
                old_starts = starts[:, 0].contiguous() if starts.ndim == 2 else starts
                baseline = auto._replace(chunk_starts=old_starts)
            else:
                baseline = auto._replace(empty_rows=full_empty)
            layouts[f"{baseline_name}{block}"] = baseline, 0.0
            layouts[f"{candidate_name}{block}"] = auto, setup_us
        if args.profile:
            layouts = {args.profile: layouts[args.profile]}
        for width, seed in product(args.widths, args.seeds):
            generator = torch.Generator(device="cuda").manual_seed(seed)
            dtype = DTYPES[args.dtype]
            values = torch.randn(columns.shape, device="cuda", dtype=dtype, generator=generator).mul_(0.25)
            dense = torch.randn((shape[1], width), device="cuda", dtype=dtype, generator=generator).mul_(0.25)
            out = torch.empty((shape[0], width), device="cuda", dtype=torch.float32)
            reference = torch.sparse_csr_tensor(offsets, columns, values.double(), size=shape)
            expected = torch.sparse.mm(reference, dense.double())
            methods = {
                name: (partial(edge_grid_csr_spmm, offsets, columns, values, dense, plan, out=out,
                               feature_tile=args.feature_tile if name.startswith("fused") else 1),
                       sum(t.nbytes for t in plan[:5]), setup_us)
                for name, (plan, setup_us) in layouts.items()
            }
            cross_errors = {}
            if not args.profile:
                for block in (128, 256):
                    baseline = methods[f"{baseline_name}{block}"][0]().clone()
                    out.fill_(float("nan"))
                    candidate = methods[f"{candidate_name}{block}"][0]()
                    tolerance = 3e-5 if feature_experiment and width > 1 else 0
                    torch.testing.assert_close(candidate, baseline, atol=tolerance, rtol=tolerance)
                    cross_errors[f"{candidate_name}{block}"] = (out - baseline).abs().max().item()
            for row in sample_case(methods, out, dense, expected, args, rng):
                plan = layouts[row["method"]][0]
                bitmap = plan.empty_rows.ndim == 2
                records.append(dict(matrix=Path(matrix).name, dtype=args.dtype, width=width, seed=seed,
                                    rows=shape[0], empty_count=full_empty.numel(), bitmap=int(bitmap),
                                    empty_bytes=plan.empty_rows.nbytes, limits=int(plan.chunk_starts.ndim == 2),
                                    chunk_bytes=plan.chunk_starts.nbytes,
                                    max_cross_error=cross_errors.get(row["method"], 0.0), **row))
            status = "FP64 checked; profile recorded" if args.profile else "paired FP64 and replay checked"
            print(Path(matrix).name, width, seed, status, flush=True)
    if args.out:
        with args.out.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)


if __name__ == "__main__":
    main()
