"""Compare physical row strides at a fixed logical GEMM shape."""

import argparse
import csv
import random
import statistics

import torch

from torch_gpu_optimization.linear.linear_splitk import linear_splitk
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


def pitched(tensor):
    rows, width = tensor.shape
    pitch = ((width + 127) // 128) * 128
    storage = tensor.new_full((rows, pitch), float("nan"))
    view = storage[:, :width]
    return view.copy_(tensor)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", choices=("original", "input", "weight", "both"))
    parser.add_argument("--profile-tile-k", type=int, default=128, choices=(32, 64, 128))
    parser.add_argument("--full-k-sweep", action="store_true")
    parser.add_argument("--profile-full-k", action="store_true")
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select exactly one of --out and --profile")
    if (args.full_k_sweep and args.profile) or (args.profile_full_k and not args.profile):
        parser.error("use sweep or profile options in their corresponding mode")
    torch.manual_seed(args.seed)
    order = random.Random(args.seed)
    rows = []
    for m, n, k in (((65, 2049, 1025),) if args.profile else ((65, 2049, 1025), (129, 4096, 2049))):
        a, w = (torch.randn((size, k), device="cuda", dtype=torch.float16) for size in (m, n))
        aligned_a, aligned_w = pitched(a), pitched(w)
        layouts = {"original": (a, w), "input": (aligned_a, w),
                   "weight": (a, aligned_w), "both": (aligned_a, aligned_w)}
        if args.full_k_sweep:
            layouts = {name: layouts[name] for name in ("original", "weight", "both")}
            layouts.update({name + "-full": operands for name, operands in layouts.copy().items()})
        out = a.new_empty((m, n))
        reference = (a.double() @ w.double().T).half() if not args.profile else None
        for splits in ((1,) if args.profile else (1, 4)):
            for bk in ((args.profile_tile_k,) if args.profile else (32, 64, 128)):
                def run(layout):
                    left, right = layouts[layout.removesuffix("-full")]
                    full = args.profile_full_k if args.profile else layout.endswith("-full")
                    return linear_splitk(left, right, tile_m=32 if m == 65 else 64, tile_k=bk,
                                         group_m=4, splits=splits, full_k=full, out=out)

                if args.profile:
                    run(args.profile)
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    try:
                        for _ in range(32):
                            run(args.profile)
                        torch.cuda.synchronize()
                    finally:
                        torch.cuda.cudart().cudaProfilerStop()
                    return
                graphs = {}
                outputs = {}
                for layout in layouts:
                    actual = run(layout)
                    torch.testing.assert_close(actual, reference, atol=.125, rtol=.002)
                    outputs[layout] = actual.clone()
                    graphs[layout], _ = capture(lambda: run(layout))
                a.neg_()
                aligned_a.neg_()
                for layout, graph in graphs.items():
                    graph.replay()
                    torch.testing.assert_close(out, -outputs[layout], atol=0, rtol=0)
                    for _ in range(10):
                        graph.replay()
                torch.cuda.synchronize()
                samples = {layout: [] for layout in layouts}
                names = list(layouts)
                for _ in range(7):
                    order.shuffle(names)
                    for layout in names:
                        samples[layout].append(measure(graphs[layout]))
                for layout, times in samples.items():
                    left, right = layouts[layout]
                    rows.append(dict(m=m, n=n, k=k, splits=splits, bk=bk, seed=args.seed, layout=layout,
                                     a_pitch=left.stride(0), w_pitch=right.stride(0),
                                     operand_bytes=sum(t.untyped_storage().nbytes() for t in (left, right)),
                                     graph_us=statistics.median(times),
                                     rounds_us=" ".join(f"{v:.5f}" for v in times)))
                a.neg_()
                aligned_a.neg_()
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
