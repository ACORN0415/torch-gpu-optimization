"""Measure the Split-K producer warp count with one packed weight and workspace."""

import argparse
import csv
from functools import partial
import random
from statistics import median

import torch

from cutlass_linear_compare_bench import split_workspace_bytes
from linear_deep_odd_cutlass_bench import PREPARED_SPLITS, SHAPES as ODD_SHAPES, profile
from linear_splitk import linear_splitk, pack_linear_rows
from sparse_weight_residual_tune import capture, measure


SHAPES = (*ODD_SHAPES, (1, 192, 65536), (16, 1536, 16384), (4, 384, 32768))
SPLITS = (*PREPARED_SPLITS, 32, 4, 16)
WARPS = (1, 2, 4, 8)
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--case", type=int, choices=range(len(SHAPES)))
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--out")
    parser.add_argument("--profile", type=int, choices=WARPS)
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or (args.profile is not None and args.case is None):
        parser.error("select --out or --case with --profile")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dtype = DTYPES[args.dtype]
    tolerance = dict(atol=0.125, rtol=0.004 if dtype == torch.float16 else 0.008)
    rows = []
    cases = range(len(SHAPES)) if args.case is None else (args.case,)
    for case in cases:
        m, n, k = SHAPES[case]
        a, w = (torch.randn((size, k), device="cuda", dtype=dtype) for size in (m, n))
        out = a.new_empty((m, n))
        packed = pack_linear_rows(w)
        splits = SPLITS[case]
        bytes_ = split_workspace_bytes(m, n, k, 64, splits)
        workspace = a.new_empty((bytes_ // (m * n * 4), m, n), dtype=torch.float32)
        run = partial(linear_splitk, a, packed, tile_m=16, tile_n=32, tile_k=64, splits=splits,
                      compact_splits=True, full_k=True, out=out, workspace=workspace)
        if args.profile is not None:
            selected = partial(run, producer_warps=args.profile)
            selected()
            torch.cuda.synchronize()
            profile(selected, True)
            return
        calls = {str(warps): partial(run, producer_warps=warps) for warps in WARPS}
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
            rows.append(dict(m=m, n=n, k=k, seed=args.seed, dtype=args.dtype, splits=splits,
                             producer_warps=name, workspace_bytes=bytes_ if name != "torch" else "",
                             max_abs_from_fp64=errors[name], graph_us=median(times),
                             rounds_us=" ".join(f"{v:.5f}" for v in times)))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
