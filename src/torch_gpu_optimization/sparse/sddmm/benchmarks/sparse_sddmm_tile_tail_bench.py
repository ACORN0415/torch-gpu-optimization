"""Compare a joint Tensor Core and SIMT grid with separate SDDMM launches."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median

import torch

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_hybrid_bench import make_mask
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import timed_eager
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def fixture(spec, seed, matrix_dir):
    pattern, sep, size = spec.partition(":")
    if sep:
        n = int(size)
        if pattern not in ("block", "mixed", "irregular") or n < 1:
            raise ValueError("Expected block:N, mixed:N, or irregular:N with a positive size")
        offsets, cols = make_mask(n, pattern, seed)
        return offsets, cols, (n, n)
    offsets, cols, _, shape = load_matrix(matrix_dir / spec)
    return offsets, cols, shape


def wide_reference(a, b, rows, cols):
    dots, magnitudes = [], []
    batch = max(1, (1 << 20) // a.shape[1])
    for r, c in zip(rows.split(batch), cols.split(batch)):
        products = a[r].double() * b[c].double()
        dots.append(products.sum(1))
        magnitudes.append(products.abs().sum(1))
    return torch.cat(dots), torch.cat(magnitudes)


def check_output(actual, expected, magnitudes):
    if magnitudes is None:
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=3e-5)
        return None, None
    # Scale the absolute error by the sum of product magnitudes so that
    # cancellation does not imply a near-zero tolerance for a wide dot.
    eps = torch.finfo(torch.float32).eps
    error = (actual.double() - expected).abs()
    normalized = error / torch.where(magnitudes > 0, magnitudes * eps, 1.0)
    limit = (magnitudes > 0).to(normalized.dtype) * 8.0
    torch.testing.assert_close(torch.maximum(normalized, limit), limit, rtol=0, atol=0)
    if not error.numel():
        return 0.0, 0.0
    return error.max().item(), normalized.max().item()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", nargs="+", default=["mixed:1024", "mixed:4096", "irregular:4096"])
    parser.add_argument("--matrix-dir", type=Path, default=Path("."))
    parser.add_argument("--widths", type=int, nargs="+", default=[64, 79, 128])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--dtype", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=("separate", "one-grid"))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("choose an output CSV or a profiling method")
    if min(*args.widths, args.rounds, args.calls) < 1 or max(args.widths) > 1024:
        parser.error("expected widths in [1, 1024] and positive rounds and calls")
    if args.profile and any(len(x) != 1 for x in (args.fixtures, args.widths, args.seeds)):
        parser.error("profiling uses exactly one fixture, width and seed")
    torch.set_num_threads(2)
    dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    rows_csv = []
    options = dict(tail_split_features=True, tail_fuse_queues=True)
    for case in args.fixtures:
        for seed in args.seeds:
            offsets, cols, shape = fixture(case, seed, args.matrix_dir)
            rows_gpu = torch.arange(shape[0]).repeat_interleave(offsets.diff()).cuda()
            cols_gpu = cols.cuda()
            plan = make_hybrid_plan(offsets, cols, shape, minimum=64, tail_order="csr",
                                    panel_columns=True, compact_tail=True, compact_mapping=True,
                                    tail_row_segment_size=16, tail_row_min_run=8).to("cuda")
            for width in args.widths:
                torch.manual_seed(seed)
                a, b = [torch.randn((dim, width), device="cuda", dtype=dtype) for dim in shape]
                methods = {
                    "separate": lambda: sampled_dot_hybrid(a, b, plan, **options),
                    "one-grid": lambda: sampled_dot_hybrid(a, b, plan, fuse_tile_tail=True, **options),
                }
                if args.profile:
                    fn = methods[args.profile]
                    fn()
                    torch.cuda.synchronize()
                    profile(fn, True)
                    return
                expected, magnitudes = (wide_reference(a, b, rows_gpu, cols_gpu) if width > 512
                                        else (reference(a, b, rows_gpu, cols_gpu), None))
                outputs = {name: fn() for name, fn in methods.items()}
                errors = {name: check_output(actual, expected, magnitudes) for name, actual in outputs.items()}
                torch.testing.assert_close(outputs["separate"].view(torch.int32),
                                           outputs["one-grid"].view(torch.int32), rtol=0, atol=0)

                def batch(fn):
                    latest = None
                    for _ in range(args.calls):
                        latest = fn()
                    return latest

                graphs = {name: capture(lambda: batch(fn)) for name, fn in methods.items()}
                a.neg_()
                for graph, end in graphs.values():
                    end.fill_(float("nan"))
                    graph.replay()
                    check_output(end, -expected, magnitudes)
                torch.testing.assert_close(graphs["separate"][1].view(torch.int32),
                                           graphs["one-grid"][1].view(torch.int32), rtol=0, atol=0)
                rng = random.Random(seed)
                for clock in ("graph-gpu", "eager-wall"):
                    samples = {name: [] for name in methods}
                    names = list(methods)
                    for _ in range(args.rounds):
                        rng.shuffle(names)
                        for name in names:
                            value = (timed_replay(graphs[name][0], args.calls) if clock == "graph-gpu"
                                     else timed_eager(methods[name], args.calls))
                            samples[name].append(value)
                    for name, values in samples.items():
                        rows_csv.append(dict(
                            fixture=case, rows=shape[0], cols=shape[1], width=width, dtype=args.dtype,
                            seed=seed, nnz=plan.nnz, tiles=plan.blocks.shape[0], tail=plan.tail_cols.numel(),
                            clock=clock, method=name, median_us=median(values),
                            fp64_max_abs_error=errors[name][0], fp64_max_error_in_eps=errors[name][1],
                            rounds_us=" ".join(f"{v:.5f}" for v in values),
                        ))
            print(case, args.dtype, seed, "passed", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(rows_csv[0]), lineterminator="\n")
        csv_writer.writeheader()
        csv_writer.writerows(rows_csv)


if __name__ == "__main__":
    main()
