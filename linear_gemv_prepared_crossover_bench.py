"""Compare single-launch SIMT GEMV with prepared Tensor Core Split-K."""

import argparse
import csv
import random
from statistics import median

import torch

from linear_deep_odd_cutlass_bench import profile
from linear_gemv_split import prepare_gemv_split
from linear_splitk import deep_splitk_config, pack_linear_rows, prepare_deep_splitk
from sparse_weight_residual_tune import capture, measure


SHAPES = (
    (32, 196608), (63, 131075), (191, 65539), (256, 16384),
    (513, 8209), (1024, 4096), (2048, 4096), (4096, 4096),
)
HOLDOUT_SHAPES = ((48, 163843), (96, 98307), (257, 12291), (640, 8195), (3072, 4096))
DIRECT = {
    f"direct-r{rows}-bk{bk}-w{warps}": (rows, bk, warps)
    for rows, bk, warps in (
        (1, 256, 2), (1, 512, 4), (1, 1024, 4), (2, 512, 4),
        (2, 1024, 4), (4, 512, 4), (4, 1024, 4), (4, 256, 2), (8, 512, 4),
    )
}
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
PIPELINED = {
    f"{name}-stage{depth}": (DIRECT[name], depth)
    for name in ("direct-r1-bk256-w2", "direct-r1-bk1024-w4", "direct-r4-bk1024-w4")
    for depth in (2, 3, 4)
}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--case", type=int)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--out")
    parser.add_argument("--pipeline-sweep", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--profile", choices=("torch", "tensor-core", "simt-split", *DIRECT, *PIPELINED))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or (args.profile and args.case is None):
        parser.error("select --out or --case with --profile")
    shapes = HOLDOUT_SHAPES if args.holdout else SHAPES
    if args.case is not None and not 0 <= args.case < len(shapes):
        parser.error("--case is out of range for this shape set")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dtype = DTYPES[args.dtype]
    cases = range(len(shapes)) if args.case is None else (args.case,)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    for case in cases:
        n, k = shapes[case]
        a, w = (torch.randn((size, k), device="cuda", dtype=dtype) for size in (1, n))
        packed = pack_linear_rows(w)
        out = a.new_empty((1, n))
        splits = deep_splitk_config(1, n, k, sms)["splits"]
        block = 16 if n <= 256 and splits >= 64 else 32 if n <= 1024 and splits >= 32 else 256
        calls = {"torch": lambda: torch.mm(a, w.T, out=out)}
        calls["tensor-core"] = prepare_deep_splitk(a, packed, splits=splits, stages=2 if k % 2 else None,
                                                   reduction_block=block, out=out)
        calls["simt-split"] = prepare_gemv_split(a, packed, splits=16, rows_per_cta=2, block_k=512,
                                                  num_warps=4, fast_bulk=True, out=out)
        for name, (tile, bk, warps) in DIRECT.items():
            calls[name] = prepare_gemv_split(a, packed, splits=1, rows_per_cta=tile, block_k=bk,
                                            num_warps=warps, fast_bulk=True, out=out)
        if args.pipeline_sweep or args.profile in PIPELINED:
            for name, ((tile, bk, warps), depth) in PIPELINED.items():
                calls[name] = prepare_gemv_split(a, packed, splits=1, rows_per_cta=tile, block_k=bk,
                                                num_warps=warps, fast_bulk=True, loop_stages=depth, out=out)
        if args.profile:
            run = calls[args.profile]
            run()
            torch.cuda.synchronize()
            profile(run, True)
            return
        ref = (a.double() @ w.double().T).to(dtype)
        tolerance = dict(atol=0.125, rtol=0.004 if dtype == torch.float16 else 0.008)
        graphs = {}
        errors = {}
        for name, run in calls.items():
            out.fill_(float("nan"))
            run()
            torch.testing.assert_close(out, ref, **tolerance)
            errors[name] = (out.float() - ref.float()).abs().max().item()
            graphs[name], _ = capture(run)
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
            rows.append(dict(n=n, k=k, seed=args.seed, dtype=args.dtype, method=name,
                             tensor_core_splits=splits, tensor_core_reduce_block=block,
                             max_abs_from_fp64=errors[name], graph_us=median(times),
                             rounds_us=" ".join(f"{v:.5f}" for v in times)))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
