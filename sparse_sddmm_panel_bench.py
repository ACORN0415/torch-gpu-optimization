"""Compare global and panel-local key orders for CSR SDDMM."""

import argparse
import csv
from functools import partial
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
from scipy import sparse
import torch

from linear_deep_odd_cutlass_bench import profile
from linear_gemv_reducer_bench import repeat, timed_replay
from sparse_sddmm import make_compact_rows, sampled_dot, sampled_dot_compact
from sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from sparse_sddmm_reorder_bench import orders, reference
from sparse_spmm_locality_bench import load_matrix
from sparse_weight_residual_tune import capture


FIXTURES = ("panel-mixed", "bcsstk17.tar.gz", "ca-GrQc.txt.gz", "p2p-Gnutella31.txt.gz", "wiki-Vote.txt.gz")
METHODS = ("edge", "compact-edge", "natural", "global-rcm", "panel", "row-rcm-panel")
TAIL_METHODS = ("edge", "compact-edge", "panel", "panel-compact", "panel-csr", "panel-csr-compact")
CALLS = 16


def panel_mask(seed):
    rng = np.random.default_rng(seed)
    m, n = 4096, 8192
    bases = np.stack([rng.choice(n, 16, replace=False) for _ in range(m // 16)])
    shared = np.repeat(bases, 16, axis=0)
    noisy = rng.integers(0, n, size=(m, 4))
    keys = np.concatenate((shared, noisy), axis=1).ravel()
    rows = np.repeat(np.arange(m), 20)
    pattern = sparse.csr_matrix((np.ones(len(rows), dtype=np.int32), (rows, keys)), shape=(m, n))
    return torch.from_numpy(pattern.indptr).int(), torch.from_numpy(pattern.indices).int(), pattern.shape


def pattern_fixture(name, directory, seed):
    if name == "panel-mixed":
        return panel_mask(seed)
    offsets, cols, _, shape = load_matrix(directory / name)
    return offsets, cols, shape


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--case", choices=range(len(FIXTURES)), type=int)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--minimum", type=int, default=128)
    parser.add_argument("--out")
    parser.add_argument("--tail-sweep", action="store_true")
    parser.add_argument("--profile", choices=sorted(set(METHODS + TAIL_METHODS)))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or (args.profile and args.case is None):
        parser.error("select --out or --case with --profile")
    if args.profile and args.profile not in (TAIL_METHODS if args.tail_sweep else METHODS):
        parser.error("select a profile method available in the chosen sweep")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_num_threads(2)
    cases = range(len(FIXTURES)) if args.case is None else (args.case,)
    results = []
    for case in cases:
        name = FIXTURES[case]
        offsets, cols, shape = pattern_fixture(name, args.matrix_dir, args.seed)
        row_ids = torch.arange(shape[0], dtype=torch.int32).repeat_interleave(offsets.diff())
        a, b = (torch.randn((size, 128), device="cuda", dtype=torch.bfloat16) for size in shape)
        row_ids_gpu, cols_gpu = row_ids.cuda(), cols.cuda()
        start = perf_counter_ns()
        compact = make_compact_rows(offsets)
        compact_ms = (perf_counter_ns() - start) / 1e6
        compact = compact.to("cuda")
        calls = {
            "edge": partial(sampled_dot, a, b, row_ids_gpu, cols_gpu),
            "compact-edge": partial(sampled_dot_compact, a, b, compact, cols_gpu),
        }
        edge_bytes = row_ids_gpu.nbytes + cols_gpu.nbytes
        compact_bytes = compact.nbytes + cols_gpu.nbytes
        plan_info = {
            "edge": (0, cols.numel(), edge_bytes, 0, edge_bytes),
            "compact-edge": (0, cols.numel(), compact_bytes, compact_ms, compact_bytes),
        }
        reorder_ms = 0
        if args.tail_sweep:
            options = {
                "panel": dict(panel_columns=True),
                "panel-compact": dict(panel_columns=True, compact_tail=True),
                "panel-csr": dict(panel_columns=True, tail_order="csr"),
                "panel-csr-compact": dict(panel_columns=True, tail_order="csr", compact_tail=True),
            }
        else:
            start = perf_counter_ns()
            matrix = sparse.csr_matrix((np.ones(cols.numel(), dtype=np.int8), cols.numpy(), offsets.numpy()),
                                       shape=shape)
            row_order, col_order = orders(matrix)
            reorder_ms = (perf_counter_ns() - start) / 1e6
            options = {
                "natural": {},
                "global-rcm": dict(row_order=row_order, col_order=col_order),
                "panel": dict(panel_columns=True),
                "row-rcm-panel": dict(row_order=row_order, panel_columns=True),
            }
        for method, opts in options.items():
            if args.profile and args.profile != method:
                continue
            start = perf_counter_ns()
            plan = make_hybrid_plan(offsets, cols, shape, minimum=args.minimum, compact_mapping=True,
                                    bucket_tiles=True, **opts)
            plan_ms = (perf_counter_ns() - start) / 1e6
            index_bytes = plan.tail_rows.nbytes + plan.tail_cols.nbytes
            if plan.tail_row_bases is not None:
                index_bytes += plan.tail_row_bases.nbytes
            plan_info[method] = (len(plan.blocks), len(plan.tail_cols), plan.nbytes,
                                 plan_ms + (reorder_ms if "rcm" in method else 0), index_bytes)
            calls[method] = partial(sampled_dot_hybrid, a, b, plan.to("cuda"))
        if args.profile:
            run = calls[args.profile]
            run()
            torch.cuda.synchronize()
            profile(run, True)
            return

        expected = reference(a, b, row_ids_gpu, cols_gpu)
        graphs, outputs, errors = {}, {}, {}
        for method, run in calls.items():
            actual = run()
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)
            errors[method] = (actual - expected).abs().max().item()
            graphs[method], outputs[method] = capture(lambda: repeat(run, CALLS))
        a.neg_()
        for method, graph in graphs.items():
            outputs[method].fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(outputs[method], -expected, atol=3e-5, rtol=2e-5)
        torch.cuda.synchronize()
        names = list(calls)
        samples = {method: [] for method in names}
        for _ in range(9):
            rng.shuffle(names)
            for method in names:
                samples[method].append(timed_replay(graphs[method], CALLS))
        for method, values in samples.items():
            tiles, tail, plan_bytes, prep_ms, index_bytes = plan_info[method]
            results.append(dict(matrix=name, m=shape[0], n=shape[1], nnz=cols.numel(), seed=args.seed,
                                minimum=args.minimum, method=method, tiles=tiles, simt_edges=tail,
                                plan_bytes=plan_bytes, tail_index_bytes=index_bytes,
                                cpu_prep_ms=prep_ms, max_abs_error=errors[method],
                                graph_us=median(values), rounds_us=" ".join(f"{value:.5f}" for value in values)))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
