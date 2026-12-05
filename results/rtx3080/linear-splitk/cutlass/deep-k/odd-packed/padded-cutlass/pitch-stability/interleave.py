"""Time one prepared replay immediately after a selected predecessor graph."""

import argparse
import csv
from functools import partial
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench import CUTLASS_METHODS, Cutlass
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import PaddedOperands, PREPARED_SPLITS, SHAPES
from torch_gpu_optimization.linear.linear_splitk import linear_splitk, prepare_deep_splitk
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", type=int, default=1)
    parser.add_argument("--library", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    rng = random.Random(args.phase)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    cutlass = Cutlass(args.library)
    native_splitk = CUTLASS_METHODS.index("cutlass-splitk-64")
    rows = []
    for case, ((m, n, k), splits) in enumerate(zip(SHAPES, PREPARED_SPLITS)):
        a, w = (torch.randn((size, k), device="cuda", dtype=torch.float16) for size in (m, n))
        out = a.new_empty((m, n))
        prepared = prepare_deep_splitk(a, w, splits=splits, out=out)
        ref = (a.double() @ w.double().T).half()
        storage = PaddedOperands(a, w, 8)
        plan, status = cutlass.create(native_splitk, storage.activation, storage.weight, storage.output, splits)
        if status:
            raise RuntimeError(f"Case {case} CUTLASS plan status {status}")
        try:
            calls = {
                "prepared": prepared,
                "unpacked": partial(linear_splitk, a, w, tile_n=32, tile_k=64, full_k=True,
                                    splits=splits, compact_splits=True, out=out),
                "torch": lambda: torch.mm(a, w.T, out=out),
                "cutlass": partial(storage.execute, partial(cutlass.run, plan, storage.output), copy_out=out),
            }
            graphs = {}
            for name, run in calls.items():
                torch.testing.assert_close(run(), ref, atol=0.125, rtol=0.002)
                graphs[name], _ = capture(run)
            a.neg_()
            for graph in graphs.values():
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(out, -ref, atol=0.125, rtol=0.002)
            names = list(graphs)
            target = graphs["prepared"]
            values = {name: [] for name in names}
            stamps = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                      for _ in range(30)]
            for start, stop in stamps:
                start.record()
                stop.record()
            torch.cuda.synchronize()
            for _ in range(7):
                rng.shuffle(names)
                for name in names:
                    for start, stop in stamps:
                        graphs[name].replay()
                        start.record()
                        target.replay()
                        stop.record()
                    torch.cuda.synchronize()
                    values[name].append(median(start.elapsed_time(stop) * 1000 for start, stop in stamps))
            for name in names:
                rows.append(dict(m=m, n=n, k=k, phase=args.phase, predecessor=name,
                                 graph_us=median(values[name]),
                                 rounds_us=" ".join(f"{v:.5f}" for v in values[name])))
        finally:
            torch.cuda.synchronize()
            cutlass.lib.destroy_plan(plan)
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
