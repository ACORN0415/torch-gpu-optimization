"""Measure tile traversal effects at fixed GEMM geometry and split count."""

import argparse
import csv
import random
import statistics

import torch

from torch_gpu_optimization.linear.linear_splitk import linear_splitk
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", type=int, choices=(1, 4, 8))
    parser.add_argument("--profile-tile-m", type=int, default=16, choices=(16, 32, 64))
    parser.add_argument("--tile-sweep", action="store_true")
    parser.add_argument("--profile-stages", type=int, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--stage-sweep", action="store_true")
    parser.add_argument("--profile-tile-k", type=int, default=32, choices=(32, 64, 128))
    parser.add_argument("--k-sweep", action="store_true")
    parser.add_argument("--profile-odd", action="store_true")
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select exactly one of --out and --profile")
    if sum((args.tile_sweep, args.stage_sweep, args.k_sweep)) > 1:
        parser.error("select one sweep at a time")
    if args.profile and (args.tile_sweep or args.stage_sweep or args.k_sweep):
        parser.error("use explicit tile and stage settings for profiling")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    profile_case = (65, 2049, 1025) if args.profile_odd else (512, 4096, 4096)
    cases = (profile_case,) if args.profile else (
        (65, 2049, 1025), (129, 4096, 2048), (512, 4096, 4096), (1024, 2048, 1024),
    )
    rows = []
    order = random.Random(args.seed)
    for m, n, k in cases:
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        w = torch.randn(n, k, device="cuda", dtype=a.dtype)
        out = torch.empty((m, n), device=a.device, dtype=a.dtype)
        reference = (a.double() @ w.double().T).half() if not args.profile else None
        for splits in ((1,) if args.profile else (1, 4)):
            def run(group, tile_m=16, stages=None, tile_k=32):
                return linear_splitk(a, w, splits=splits, group_m=group, tile_m=tile_m, stages=stages, tile_k=tile_k, out=out)

            if args.profile:
                run(args.profile, args.profile_tile_m, args.profile_stages, args.profile_tile_k)
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                try:
                    for _ in range(32):
                        run(args.profile, args.profile_tile_m, args.profile_stages, args.profile_tile_k)
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.cudart().cudaProfilerStop()
                return
            original = run(1).clone()
            torch.testing.assert_close(original, reference, atol=0.125, rtol=0.002)
            graphs = {}
            controls = {}
            configs = [(16, g, None, 32) for g in (1, 2, 4, 8)]
            if args.tile_sweep:
                configs = [(tile_m, group, None, 32) for tile_m in (16, 32, 64) for group in (1, 4, 8)]
            if args.stage_sweep:
                width = 32 if m < 128 else 64
                configs = [(width, 4, stages, 32) for stages in (None, 1, 2, 3, 4, 5)]
            if args.k_sweep:
                width = 32 if m < 128 else 64
                configs = [(width, 4, None, tile_k) for tile_k in (32, 64, 128)]
            stage_control = None
            for tile_m, group, stages, tile_k in configs:
                result = run(group, tile_m, stages, tile_k)
                if args.stage_sweep:
                    if stage_control is None:
                        stage_control = result.clone()
                    else:
                        torch.testing.assert_close(result, stage_control, atol=0, rtol=0)
                if tile_m == 16:
                    torch.testing.assert_close(result, original, atol=0, rtol=0)
                else:
                    torch.testing.assert_close(result, reference, atol=0.125, rtol=0.002)
                name = f"{tile_m}:{group}" if args.tile_sweep else str(group)
                if args.stage_sweep:
                    name = str(stages) if stages is not None else "default"
                if args.k_sweep:
                    name = str(tile_k)
                controls[name] = result.clone()
                graphs[name], _ = capture(lambda: run(group, tile_m, stages, tile_k))
            graphs["torch"], _ = capture(lambda: torch.mm(a, w.T, out=out))
            a.neg_()
            for name, graph in graphs.items():
                graph.replay()
                if name == "torch":
                    torch.testing.assert_close(out, -reference, atol=0.125, rtol=0.002)
                else:
                    torch.testing.assert_close(out, -controls[name], atol=0, rtol=0)
                for _ in range(10):
                    graph.replay()
            torch.cuda.synchronize()
            samples = {name: [] for name in graphs}
            keys = list(graphs)
            for _ in range(7):
                order.shuffle(keys)
                for name in keys:
                    samples[name].append(measure(graphs[name]))
            for name, times in samples.items():
                rows.append(dict(m=m, n=n, k=k, splits=splits, raster=name, seed=args.seed,
                                 graph_us=statistics.median(times), timings=" ".join(f"{v:.5f}" for v in times)))
            a.neg_()
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
