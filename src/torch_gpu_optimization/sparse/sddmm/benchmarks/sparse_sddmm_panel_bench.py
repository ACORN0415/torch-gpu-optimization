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

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import make_compact_rows, sampled_dot, sampled_dot_compact
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import orders, reference
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


FIXTURES = ("panel-mixed", "bcsstk17.tar.gz", "ca-GrQc.txt.gz", "p2p-Gnutella31.txt.gz", "wiki-Vote.txt.gz")
ROW_FIXTURES = (*FIXTURES, "row-runs")
SELECTIVE_FIXTURES = (*ROW_FIXTURES, "row-imbalanced")
HOLDOUT_FIXTURES = ("ca-HepTh.txt.gz", "email-Eu-core.txt.gz")
METHODS = ("edge", "compact-edge", "natural", "global-rcm", "panel", "row-rcm-panel")
TAIL_METHODS = ("edge", "compact-edge", "panel", "panel-compact", "panel-csr", "panel-csr-compact")
TAIL_GEOMETRIES = ((4, 1), (8, 2), (8, 4), (16, 2), (16, 4), (32, 2), (32, 4))
GEOMETRY_METHODS = {
    f"{kind}-e{edges}-w{warps}": (kind, dict(tail_edges_per_program=edges, tail_num_warps=warps))
    for kind in ("raw", "compact") for edges, warps in TAIL_GEOMETRIES
}
FEATURE_METHODS = {
    f"{label}-e{edges}-w{warps}": ("compact", dict(
        tail_edges_per_program=edges, tail_num_warps=warps, tail_split_features=label == "split"
    ))
    for label in ("padded", "split") for edges, warps in TAIL_GEOMETRIES
}
ROW_METHODS = {
    "compact-padded-e4-w1": ("compact", dict(tail_edges_per_program=4, tail_num_warps=1)),
    **{
        f"{kind}-e{edges}-w{warps}": (kind, dict(
            tail_edges_per_program=edges, tail_num_warps=warps, tail_split_features=True
        ))
        for kind, size in (("compact", 32), ("row8", 8), ("row16", 16), ("row32", 32))
        for edges, warps in TAIL_GEOMETRIES if edges <= size
    },
}
SELECTIVE_METHODS = {
    **ROW_METHODS,
    **{
        f"min{threshold}-e{edges}-w{warps}": (f"min{threshold}", dict(
            tail_edges_per_program=edges, tail_num_warps=warps, tail_split_features=True
        ))
        for threshold in (4, 8, 16, 32)
        for edges, warps in ((4, 1), (8, 2), (16, 2), (32, 4))
    },
    **{
        f"fused{threshold}-e{edges}-w{warps}": (f"min{threshold}", dict(
            tail_edges_per_program=edges, tail_num_warps=warps, tail_split_features=True, tail_fuse_queues=True
        ))
        for threshold in (4, 8, 16, 32) for edges, warps in ((4, 1), (8, 2))
    },
}
QUEUE_METHODS = {
    name: options for name, options in SELECTIVE_METHODS.items()
    if name.startswith(("compact-", "min8-", "fused8-")) or name in (
        "row8-e8-w2", "row16-e4-w1", "row16-e8-w2", "row32-e4-w1", "row32-e16-w2", "row32-e32-w4"
    )
}
for flat, segment, fused in (
    ((4, 1), (8, 1), True), ((8, 1), (4, 1), True),
    ((8, 2), (16, 2), True), ((16, 2), (8, 2), True),
    ((32, 4), (8, 2), False), ((32, 4), (16, 2), False),
    ((16, 2), (4, 1), False), ((8, 2), (4, 1), False), ((4, 1), (8, 2), False),
):
    for use_fusion in ((False, True) if fused else (False,)):
        prefix = "fused" if use_fusion else "split"
        name = f"{prefix}-f{flat[0]}w{flat[1]}-s{segment[0]}w{segment[1]}"
        QUEUE_METHODS[name] = ("min8", dict(
            tail_edges_per_program=flat[0], tail_num_warps=flat[1], tail_split_features=True,
            tail_segment_edges_per_program=segment[0], tail_segment_num_warps=segment[1],
            tail_fuse_queues=use_fusion,
        ))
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
    if name in ("row-runs", "row-imbalanced"):
        m, n = (1024 if name == "row-runs" else 4096), 8192
        rng = np.random.default_rng(seed)
        pattern = (4, 15, 33, 64, 128) if name == "row-runs" else (1, 1, 2, 2, 2, 4, 4, 8, 16, 128)
        degree = np.resize(np.array(pattern, dtype=np.int32), m)
        offsets = np.r_[np.int32(0), np.cumsum(degree, dtype=np.int32)]
        cols = np.concatenate([np.sort(rng.choice(n, value, replace=False)) for value in degree])
        return torch.from_numpy(offsets), torch.from_numpy(cols).int(), (m, n)
    offsets, cols, _, shape = load_matrix(directory / name)
    return offsets, cols, shape


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--case", type=int)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--minimum", type=int, default=128)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--out")
    parser.add_argument("--methods", nargs="+")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tail-sweep", action="store_true")
    mode.add_argument("--tail-geometry", action="store_true")
    mode.add_argument("--tail-features", action="store_true")
    mode.add_argument("--tail-rows", action="store_true")
    mode.add_argument("--tail-selective", action="store_true")
    mode.add_argument("--tail-queue-geometry", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--profile", choices=sorted(set(METHODS + TAIL_METHODS).union(
        GEOMETRY_METHODS, FEATURE_METHODS, SELECTIVE_METHODS, QUEUE_METHODS
    )))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or (args.profile and args.case is None):
        parser.error("select --out or --case with --profile")
    launch_methods = next((methods for enabled, methods in (
        (args.tail_queue_geometry, QUEUE_METHODS), (args.tail_selective, SELECTIVE_METHODS), (args.tail_rows, ROW_METHODS),
        (args.tail_features, FEATURE_METHODS), (args.tail_geometry, GEOMETRY_METHODS)
    ) if enabled), None)
    names = launch_methods or (TAIL_METHODS if args.tail_sweep else METHODS)
    if args.profile and args.profile not in names:
        parser.error("select a profile method available in the chosen sweep")
    if args.methods and (args.profile or not set(args.methods) <= set(names).union(("edge", "compact-edge"))):
        parser.error("select timing methods available in the chosen sweep")
    if not 1 <= args.width <= 1024:
        parser.error("select a feature width between 1 and 1024")
    selective_sweep = args.tail_selective or args.tail_queue_geometry
    row_sweep = args.tail_rows or selective_sweep
    fixtures = next((cases for enabled, cases in (
        (args.holdout, HOLDOUT_FIXTURES), (selective_sweep, SELECTIVE_FIXTURES), (args.tail_rows, ROW_FIXTURES)
    ) if enabled), FIXTURES)
    if args.case is not None and not 0 <= args.case < len(fixtures):
        parser.error("select a case index in the chosen fixture set")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_num_threads(2)
    cases = range(len(fixtures)) if args.case is None else (args.case,)
    results = []
    for case in cases:
        name = fixtures[case]
        offsets, cols, shape = pattern_fixture(name, args.matrix_dir, args.seed)
        row_ids = torch.arange(shape[0], dtype=torch.int32).repeat_interleave(offsets.diff())
        a, b = (torch.randn((size, args.width), device="cuda", dtype=torch.bfloat16) for size in shape)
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
            "edge": (0, cols.numel(), edge_bytes, 0, edge_bytes, 0, cols.numel()),
            "compact-edge": (0, cols.numel(), compact_bytes, compact_ms, compact_bytes, 0, cols.numel()),
        }
        reorder_ms = 0
        if launch_methods:
            kinds = dict.fromkeys(kind for kind, launch in launch_methods.values())
            options = {}
            for kind in kinds:
                threshold = int(kind[3:]) if kind.startswith("min") else 0
                segment_size = int(kind[3:]) if kind.startswith("row") else 32 if threshold else 0
                options[kind] = dict(panel_columns=True, tail_order="csr", compact_tail=kind != "raw",
                                     tail_row_segment_size=segment_size, tail_row_min_run=threshold)
        elif args.tail_sweep:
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
        tail_mask = None
        for kind, opts in options.items():
            launches = (
                {name: launch for name, (plan_kind, launch) in launch_methods.items() if plan_kind == kind}
                if launch_methods else {kind: {}}
            )
            if args.profile and args.profile not in launches:
                continue
            start = perf_counter_ns()
            plan = make_hybrid_plan(offsets, cols, shape, minimum=args.minimum, compact_mapping=True,
                                    bucket_tiles=True, **opts)
            plan_ms = (perf_counter_ns() - start) / 1e6
            index_bytes = plan.tail_rows.nbytes + plan.tail_cols.nbytes
            if plan.tail_row_bases is not None:
                index_bytes += plan.tail_row_bases.nbytes
            segments = 0
            if plan.tail_segments is not None:
                index_bytes += plan.tail_segments.nbytes
                segments = len(plan.tail_segments) - (plan.tail_flat_edges is None)
            if plan.tail_flat_edges is not None:
                index_bytes += plan.tail_flat_edges.nbytes
            info = (len(plan.blocks), len(plan.tail_cols), plan.nbytes,
                    plan_ms + (reorder_ms if "rcm" in kind else 0), index_bytes, segments, len(plan.tail_rows))
            gpu_plan = plan.to("cuda")
            if (args.tail_features or row_sweep) and plan.blocks.numel():
                tail_mask = torch.zeros(plan.nnz, dtype=torch.bool, device=a.device)
                tail_mask[gpu_plan.destinations.long()] = True
            for method, launch in launches.items():
                plan_info[method] = info
                calls[method] = partial(sampled_dot_hybrid, a, b, gpu_plan, **launch)
        if args.profile:
            run = calls[args.profile]
            run()
            torch.cuda.synchronize()
            profile(run, True)
            return
        if args.methods:
            calls = {method: calls[method] for method in args.methods}

        expected = reference(a, b, row_ids_gpu, cols_gpu)
        graphs, outputs, errors = {}, {}, {}
        dense_baseline = None
        dense_mask = ~tail_mask if tail_mask is not None else None

        def check_output(actual, expected, method, *, replay=False):
            nonlocal dense_baseline
            if tail_mask is None or method not in launch_methods:
                torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)
                return
            torch.testing.assert_close(actual[tail_mask], expected[tail_mask], atol=3e-5, rtol=2e-5)
            # A long Tensor Core accumulation can round differently from FP64.
            # Its output must also agree exactly across all tail settings.
            dense = actual[dense_mask]
            torch.testing.assert_close(dense, expected[dense_mask],
                                       atol=6e-5 if args.width > 512 else 3e-5, rtol=2e-5)
            if dense_baseline is None:
                dense_baseline = dense
            else:
                torch.testing.assert_close(dense, -dense_baseline if replay else dense_baseline, atol=0, rtol=0)

        for method, run in calls.items():
            actual = run()
            check_output(actual, expected, method)
            errors[method] = (actual - expected).abs().max().item()
            graphs[method], outputs[method] = capture(lambda: repeat(run, CALLS))
        a.neg_()
        for method, graph in graphs.items():
            outputs[method].fill_(float("nan"))
            graph.replay()
            check_output(outputs[method], -expected, method, replay=True)
        torch.cuda.synchronize()
        names = list(calls)
        samples = {method: [] for method in names}
        for _ in range(9):
            rng.shuffle(names)
            for method in names:
                samples[method].append(timed_replay(graphs[method], CALLS))
        for method, values in samples.items():
            tiles, tail, plan_bytes, prep_ms, index_bytes, segments, flat_edges = plan_info[method]
            results.append(dict(matrix=name, m=shape[0], n=shape[1], nnz=cols.numel(), seed=args.seed, width=args.width,
                                minimum=args.minimum, method=method, tiles=tiles, simt_edges=tail,
                                plan_bytes=plan_bytes, tail_index_bytes=index_bytes, row_segments=segments,
                                flat_edges=flat_edges,
                                cpu_prep_ms=prep_ms, max_abs_error=errors[method],
                                graph_us=median(values), rounds_us=" ".join(f"{value:.5f}" for value in values)))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
