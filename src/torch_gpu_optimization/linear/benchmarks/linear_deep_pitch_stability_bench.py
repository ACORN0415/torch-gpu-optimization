"""Isolate prepared Split-K row pitch and base offset using one weight allocation."""

import argparse
import csv
from functools import partial
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench import split_workspace_bytes
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_bench import SHAPES
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import PREPARED_SPLITS, round_up
from torch_gpu_optimization.linear.linear_splitk import linear_splitk
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


PITCH_STEPS = (0, 1, 2, 4, 8)
OFFSETS = (0, 128, 256, 512, 1024, 2048, 4096, 8192)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, choices=range(len(SHAPES)))
    parser.add_argument("--phase", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--profile", nargs=2, type=int, metavar=("PITCH_STEP", "OFFSET"))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or (args.profile and args.case is None):
        parser.error("select --out or --case and --profile")
    torch.manual_seed(17)
    rng = random.Random(args.phase)
    cases = range(len(SHAPES)) if args.case is None else (args.case,)
    rows = []
    for case in cases:
        m, n, k = SHAPES[case]
        a, w = (torch.randn((size, k), device="cuda", dtype=torch.float16) for size in (m, n))
        out = a.new_empty((m, n))
        splits = PREPARED_SPLITS[case]
        scratch = split_workspace_bytes(m, n, k, 64, splits)
        partials = a.new_empty((scratch // (m * n * 4), m, n), dtype=torch.float32)
        base_pitch = round_up(k, 128)
        maximum_pitch = base_pitch + 128 * max(PITCH_STEPS)
        storage = w.new_empty(max(OFFSETS) + n * maximum_pitch)
        configs = list((step, offset) for step in PITCH_STEPS for offset in OFFSETS)
        if args.profile:
            pair = tuple(args.profile)
            if pair not in configs:
                parser.error("unsupported pitch step or offset")
            configs = [pair]
        ref = (a.double() @ w.double().T).half()
        views, graphs = {}, {}
        for step, offset in configs:
            pitch = base_pitch + 128 * step
            weight = storage.as_strided((n, k), (pitch, 1), storage_offset=offset)
            weight.copy_(w)
            run = partial(linear_splitk, a, weight, splits=splits, tile_n=32, tile_k=64, full_k=True,
                          compact_splits=True, out=out, workspace=partials)
            out.fill_(float("nan"))
            torch.testing.assert_close(run(), ref, atol=0.125, rtol=0.002)
            graph, _ = capture(run)
            a.neg_()
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, -ref, atol=0.125, rtol=0.002)
            a.neg_()
            views[step, offset], graphs[step, offset] = weight, graph
        if args.profile:
            for _ in range(10):
                graph.replay()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStart()
            try:
                for _ in range(32):
                    graph.replay()
                torch.cuda.synchronize()
            finally:
                torch.cuda.cudart().cudaProfilerStop()
            return
        samples = {key: [] for key in configs}
        for _ in range(7):
            rng.shuffle(configs)
            for key in configs:
                views[key].copy_(w)
                for _ in range(10):
                    graphs[key].replay()
                samples[key].append(measure(graphs[key]))
        for step, offset in sorted(configs):
            times = samples[step, offset]
            rows.append(dict(m=m, n=n, k=k, phase=args.phase, splits=splits, pitch=base_pitch + 128 * step,
                             extra_pitch_elements=128 * step, offset_elements=offset,
                             extra_row_storage_bytes=n * 128 * step * w.element_size(),
                             graph_us=median(times), rounds_us=" ".join(f"{v:.5f}" for v in times)))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
