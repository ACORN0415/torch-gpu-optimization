"""Benchmark two bias linears, tanh GELU and a residual on CUDA."""

import argparse
import csv
import random
import statistics
from time import perf_counter_ns

import torch

from torch_gpu_optimization.linear.linear_splitk import linear_splitk, pack_linear_rows
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


def eager_batch(run):
    torch.cuda.synchronize()
    start = perf_counter_ns()
    for _ in range(50):
        run()
    torch.cuda.synchronize()
    return (perf_counter_ns() - start) / 50000


def incremental_peak(run):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial = torch.cuda.memory_allocated()
    run()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - initial


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--profile", choices=("torch", "fused", "reuse"))
    parser.add_argument("--profile-splits", type=int, choices=(1, 4), default=1)
    parser.add_argument("--workspace-sweep", action="store_true")
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select exactly one of --out and --profile")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    order = random.Random(args.seed)
    rows = []
    cases = ((65, 513, 2049),) if args.profile else ((65, 513, 2049), (129, 1025, 4097))
    for m, k, h in cases:
        x, w1, w2 = (torch.randn(r, c, device="cuda", dtype=torch.float16) * .1
                     for r, c in ((m, k), (h, k), (k, h)))
        b1, b2 = (torch.randn(d, device="cuda", dtype=x.dtype) for d in (h, k))
        pa, pw1, pw2 = (pack_linear_rows(t) for t in (x, w1, w2))
        h1 = x.new_empty((m, h))
        activated = x.new_empty((m, h))
        padded = x.new_full((m, ((h + 127) // 128) * 128), float("nan"))
        h2 = padded[:, :h]
        out = x.new_empty((m, k))
        tile = 32 if m == 65 else 64
        for splits in ((args.profile_splits,) if args.profile else (4,) if args.workspace_sweep else (1, 4)):
            use_workspace = args.workspace_sweep or args.profile == "reuse"
            if use_workspace and splits == 1:
                parser.error("workspace profiling requires more than one split")
            up = down = None
            if use_workspace:
                arena = torch.empty(splits * m * max(h, k), device=x.device, dtype=torch.float32)
                up = arena[:splits * m * h].view(splits, m, h)
                down = arena[:splits * m * k].view(splits, m, k)
            def torch_run():
                torch.addmm(b1, x, w1.T, out=h1)
                torch.ops.aten.gelu.out(h1, approximate="tanh", out=activated)
                torch.addmm(b2, activated, w2.T, out=out)
                return torch.add(out, x, out=out)

            def fused_run(up_workspace=None, down_workspace=None):
                linear_splitk(pa, pw1, tile_m=tile, group_m=4, full_k=True, splits=splits,
                              bias=b1, gelu="tanh", out=h2, workspace=up_workspace)
                return linear_splitk(h2, pw2, tile_m=tile, group_m=4, full_k=True, splits=splits,
                                     bias=b2, residual=x, out=out, workspace=down_workspace)

            methods = {"torch": torch_run, "fused": fused_run}
            if use_workspace:
                methods["reuse"] = lambda: fused_run(up, down)
            if args.profile:
                run = methods[args.profile]
                run()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                try:
                    for _ in range(32):
                        run()
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.cudart().cudaProfilerStop()
                return

            def reference():
                up = (x.double() @ w1.double().T + b1.double()).half()
                act = torch.nn.functional.gelu(up, approximate="tanh")
                down = (act.double() @ w2.double().T + b2.double()).half()
                return down + x

            expected = reference()
            graphs = {}
            peaks = {}
            for name, run in methods.items():
                torch.testing.assert_close(run(), expected, atol=.016, rtol=.008)
                if args.workspace_sweep:
                    peaks[name] = incremental_peak(run)
                graphs[name], _ = capture(run)
            assert torch.isnan(padded[:, h:]).all().item()
            x.neg_()
            pa.neg_()
            expected = reference()
            errors = {}
            for name, graph in graphs.items():
                graph.replay()
                torch.testing.assert_close(out, expected, atol=.016, rtol=.008)
                errors[name] = (out.float() - expected.float()).abs().max().item()
                for _ in range(10):
                    graph.replay()
            torch.cuda.synchronize()
            timings = {name: [] for name in methods}
            names = list(methods)
            for _ in range(9):
                order.shuffle(names)
                for name in names:
                    timings[name].append(measure(graphs[name]))
            eager = {name: [] for name in names}
            if args.workspace_sweep:
                for _ in range(9):
                    order.shuffle(names)
                    for name in names:
                        eager[name].append(eager_batch(methods[name]))
            for name, times in timings.items():
                rows.append(dict(rows=m, input=k, hidden=h, splits=splits, mode=name, seed=args.seed,
                                 graph_us=statistics.median(times), replay_max_abs=errors[name],
                                 eager_us=statistics.median(eager[name]) if eager[name] else None,
                                 workspace_bytes=arena.nbytes if name == "reuse" else 0,
                                 incremental_peak_bytes=peaks.get(name),
                                 rounds_us=" ".join(f"{v:.5f}" for v in times)))
            x.neg_()
            pa.neg_()
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
