"""Measure Split-K producer launch settings with shared weight and workspace."""

import argparse
import csv
from functools import partial
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench import split_workspace_bytes
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import PREPARED_SPLITS, SHAPES as ODD_SHAPES, profile
from torch_gpu_optimization.linear.linear_splitk import linear_splitk, pack_linear_rows
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


SHAPES = (*ODD_SHAPES, (1, 192, 65536), (16, 1536, 16384), (4, 384, 32768))
SPLITS = (*PREPARED_SPLITS, 32, 4, 16)
HOLDOUT_SHAPES = ((2, 160, 49152), (2, 160, 49155), (7, 640, 28672), (7, 640, 28675),
                  (15, 1792, 8192), (15, 1792, 8195))
HOLDOUT_SPLITS = (32, 32, 8, 8, 4, 4)
WARPS = (1, 2, 4, 8)
STAGES = (1, 2, 3, 4, 5)
REDUCTION_BLOCKS = (16, 32, 64, 128, 256)
REDUCTION_SHAPES = (*SHAPES, (1, 32, 196608), (1, 96, 81920), (16, 4096, 4096))
REDUCTION_SPLITS = (*SPLITS, 128, 64, 4)
REDUCTION_HOLDOUT_SHAPES = ((1, 128, 98304), (1, 63, 131075), (2, 257, 49155),
                            (1, 512, 49152), (7, 640, 28675))
REDUCTION_HOLDOUT_SPLITS = (64, 128, 32, 32, 8)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--case", type=int)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--out")
    parser.add_argument("--stage-holdout", action="store_true")
    parser.add_argument("--reduction-holdout", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", type=int, choices=WARPS)
    mode.add_argument("--profile-stage", type=int, choices=STAGES)
    mode.add_argument("--profile-reduction", type=int, choices=REDUCTION_BLOCKS)
    mode.add_argument("--stage-sweep", action="store_true")
    mode.add_argument("--reduction-sweep", action="store_true")
    args = parser.parse_args()
    profiling = any(value is not None for value in (args.profile, args.profile_stage, args.profile_reduction))
    if (args.out is not None) == profiling or (profiling and args.case is None):
        parser.error("select --out or --case with one profile option")
    if args.stage_holdout and not (args.stage_sweep or args.profile_stage is not None):
        parser.error("--stage-holdout requires a stage sweep or profile")
    if args.reduction_holdout and not (args.reduction_sweep or args.profile_reduction is not None):
        parser.error("--reduction-holdout requires a reduction sweep or profile")
    if args.stage_holdout:
        shapes, partitions = HOLDOUT_SHAPES, HOLDOUT_SPLITS
    elif args.reduction_holdout:
        shapes, partitions = REDUCTION_HOLDOUT_SHAPES, REDUCTION_HOLDOUT_SPLITS
    elif args.reduction_sweep or args.profile_reduction is not None:
        shapes, partitions = REDUCTION_SHAPES, REDUCTION_SPLITS
    else:
        shapes, partitions = SHAPES, SPLITS
    if args.case is not None and not 0 <= args.case < len(shapes):
        parser.error("--case is out of range for this study")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dtype = DTYPES[args.dtype]
    tolerance = dict(atol=0.125, rtol=0.004 if dtype == torch.float16 else 0.008)
    rows = []
    cases = range(len(shapes)) if args.case is None else (args.case,)
    for case in cases:
        m, n, k = shapes[case]
        a, w = (torch.randn((size, k), device="cuda", dtype=dtype) for size in (m, n))
        out = a.new_empty((m, n))
        packed = pack_linear_rows(w)
        splits = partitions[case]
        bytes_ = split_workspace_bytes(m, n, k, 64, splits)
        workspace = a.new_empty((bytes_ // (m * n * 4), m, n), dtype=torch.float32)
        run = partial(linear_splitk, a, packed, tile_m=16, tile_n=32, tile_k=64, splits=splits,
                      compact_splits=True, full_k=True, out=out, workspace=workspace)
        if profiling:
            selected = partial(run, producer_warps=args.profile or 4, stages=args.profile_stage,
                               reduction_block=args.profile_reduction or 256)
            selected()
            torch.cuda.synchronize()
            profile(selected, True)
            return
        if args.stage_sweep:
            calls = {"default": run}
            calls.update({str(stage): partial(run, stages=stage) for stage in STAGES})
            parameter = "stages"
        elif args.reduction_sweep:
            calls = {str(block): partial(run, reduction_block=block) for block in REDUCTION_BLOCKS}
            parameter = "reduction_block"
        else:
            calls = {str(warps): partial(run, producer_warps=warps) for warps in WARPS}
            parameter = "producer_warps"
        calls["torch"] = lambda: torch.mm(a, w.T, out=out)
        ref = (a.double() @ w.double().T).to(dtype)
        graphs = {}
        errors = {}
        for name, call in calls.items():
            out.fill_(float("nan"))
            call()
            torch.testing.assert_close(out, ref, **tolerance)
            errors[name] = (out.float() - ref.float()).abs().max().item()
            graphs[name], _ = capture(call)
        a.neg_()
        for graph in graphs.values():
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, -ref, **tolerance)
            for _ in range(10):
                graph.replay()
        torch.cuda.synchronize()
        names = list(calls)
        samples = {name: [] for name in names}
        for _ in range(11):
            rng.shuffle(names)
            for name in names:
                samples[name].append(measure(graphs[name]))
        for name, times in samples.items():
            row = dict(m=m, n=n, k=k, seed=args.seed, dtype=args.dtype, splits=splits)
            row[parameter] = name
            row.update(workspace_bytes=bytes_ if name != "torch" else "",
                       max_abs_from_fp64=errors[name], graph_us=median(times),
                       rounds_us=" ".join(f"{v:.5f}" for v in times))
            rows.append(row)
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
