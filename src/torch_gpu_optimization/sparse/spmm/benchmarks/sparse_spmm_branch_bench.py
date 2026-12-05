"""Measure branch-tuned and combined SpMM on matching inputs."""

import argparse
import csv
from functools import partial
import hashlib
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import torch

from torch_gpu_optimization._paths import REPO_ROOT

from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.spmm.sparse_spmm_balance import make_spmm_work_order
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_branch_tune import tune_spmm_branch_warps
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import bucket_spmm_tile_k, group_empty_spmm_rows, hybrid_spmm, make_spmm_tiles, prepare_spmm_weights
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_k_bucket_bench import CALLS, FIXTURES, fixture
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_suite import SYNTHETIC, shape_arg
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixtures", nargs="+", choices=FIXTURES, default=("mixed-k", "bcsstk17.tar.gz"))
    parser.add_argument("--synthetic-shapes", nargs="+", type=shape_arg, default=((1537, 2048), (8192, 8192)))
    parser.add_argument("--widths", type=int, nargs="+", default=(64, 67))
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    args = parser.parse_args()
    if min(args.widths) < 1:
        parser.error("all output widths must be positive")
    torch.set_num_threads(2)
    rows = []
    for name in dict.fromkeys(args.fixtures):
        for synth in (dict.fromkeys(args.synthetic_shapes) if name in SYNTHETIC else (None,)):
            offsets, cols, shape = fixture(name, args.matrix_dir, synth)
            cpu = bucket_spmm_tile_k(group_empty_spmm_rows(offsets, make_spmm_tiles(
                offsets, cols, minimum=0.125, cluster=name not in SYNTHETIC, compact=True)))
            orders = {strategy: make_spmm_work_order(offsets, cpu, strategy=strategy).cuda()
                      for strategy in ("heavy-first", "interleave")}
            device_plan = cpu.to("cuda")
            offsets, cols = offsets.cuda(), cols.cuda()
            for width in dict.fromkeys(args.widths):
                for seed in dict.fromkeys(args.seeds):
                    torch.manual_seed(seed)
                    rng = random.Random(seed)
                    values = torch.randn(len(cols), device="cuda", dtype=torch.float16)
                    dense = torch.randn((shape[1], width), device="cuda", dtype=torch.float16)
                    plan = prepare_spmm_weights(offsets, values, device_plan)
                    torch.cuda.synchronize()
                    started = perf_counter_ns()
                    tuned = tune_spmm_branch_warps(offsets, cols, values, dense, plan, small_tail=True)
                    tune_ms = (perf_counter_ns() - started) / 1e6
                    target = torch.empty((shape[0], width), dtype=torch.float32, device="cuda")
                    run = partial(hybrid_spmm, offsets, cols, values, dense, plan, out=target, small_tail=True)
                    counts = {
                        "combined-w2": (2, None), "combined-w4": (4, None),
                        "combined-heavy-first": (2, None), "combined-interleave": (2, None),
                        "split-w2-w2": (2, 2), "split-w4-w4": (4, 4),
                        "split-tuned": (tuned.num_warps, tuned.residual_warps),
                    }
                    methods = {
                        "combined-w2": partial(run, num_warps=2),
                        "combined-w4": partial(run, num_warps=4),
                        "combined-heavy-first": partial(run, num_warps=2, work_order=orders["heavy-first"]),
                        "combined-interleave": partial(run, num_warps=2, work_order=orders["interleave"]),
                        "split-w2-w2": partial(run, num_warps=2, residual_warps=2),
                        "split-w4-w4": partial(run, num_warps=4, residual_warps=4),
                        "split-tuned": partial(run, num_warps=tuned.num_warps, residual_warps=tuned.residual_warps),
                    }
                    csr = torch.sparse_csr_tensor(offsets, cols, values.double(), size=shape, check_invariants=True)
                    expected = (csr @ dense.double()).float()
                    graphs = {}
                    max_errors = {}
                    for method, function in methods.items():
                        target.fill_(float("nan"))
                        actual = function()
                        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=3e-5)
                        max_errors[method] = (actual - expected).abs().max().item()
                        graphs[method], _ = capture(lambda: repeat(function, CALLS))
                    dense.neg_()
                    for graph in graphs.values():
                        target.fill_(float("nan"))
                        graph.replay()
                        torch.testing.assert_close(target, -expected, atol=2e-4, rtol=3e-5)
                    torch.cuda.synchronize()
                    names = list(methods)
                    samples = {method: [] for method in methods}
                    for _ in range(9):
                        rng.shuffle(names)
                        for method in names:
                            samples[method].append(timed_replay(graphs[method], CALLS))
                    for method, timings in samples.items():
                        tensor_warps, residual_warps = counts[method]
                        rows.append(dict(matrix=name, m=shape[0], k=shape[1], n=width, seed=seed, method=method,
                                         tensor_warps=tensor_warps, residual_warps=residual_warps,
                                         tuned_tensor_warps=tuned.num_warps, tuned_residual_warps=tuned.residual_warps,
                                         tensor_probe=json.dumps([t._asdict() for t in tuned.tensor_timings]),
                                         residual_probe=json.dumps([t._asdict() for t in tuned.residual_timings]),
                                         tune_ms=tune_ms, graph_us=median(timings), max_abs_error=max_errors[method],
                                         rounds_us=" ".join(f"{v:.5f}" for v in timings)))
                    print(f"{name} {shape[0]}x{shape[1]} N={width} seed={seed}: "
                          f"Tensor Core {tuned.num_warps} warps, residual {tuned.residual_warps}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    directory = Path(__file__).resolve().parent.relative_to(REPO_ROOT)
    sources = (
        directory / "sparse_spmm_branch_bench.py",
        directory / "sparse_spmm_branch_tune.py",
        directory.parent / "sparse_spmm_hybrid.py",
        directory.parent / "sparse_spmm_balance.py",
    )
    args.out.with_suffix(".json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "source_sha256": {path.as_posix(): hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest()
                          for path in sources},
        "fixtures": args.fixtures, "synthetic_shapes": args.synthetic_shapes, "widths": args.widths, "seeds": args.seeds,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
