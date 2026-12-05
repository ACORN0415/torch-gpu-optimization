"""Compare contiguous and aligned row-pitched features in hybrid SDDMM."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median

import torch
import triton

from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench import CALLS, FIXTURES, HOLDOUT_FIXTURES, pattern_fixture
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


GEOMETRIES = ((4, 1), (8, 4), (32, 4))
LAUNCHES = {
    f"{layout}-{reduction}-e{edges}-w{warps}": (layout, reduction == "split", edges, warps)
    for layout in ("contiguous", "pitched", "query-copy", "both-copy", "unpack")
    for reduction in ("padded", "split") for edges, warps in GEOMETRIES
    if layout in ("contiguous", "pitched") or reduction == ("padded" if layout == "unpack" else "split")
}


def call_for_layout(a, b, ap, bp, plan, layout, split, edges, warps):
    def run():
        if layout in ("query-copy", "both-copy"):
            ap.copy_(a)
        if layout == "both-copy":
            bp.copy_(b)
        if layout == "unpack":
            a.copy_(ap)
            b.copy_(bp)
        x, y = (a, b) if layout in ("contiguous", "unpack") else (ap, bp)
        return sampled_dot_hybrid(x, y, plan, tail_split_features=split,
                                  tail_edges_per_program=edges, tail_num_warps=warps)
    return run


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-dir", type=Path, required=True)
    parser.add_argument("--width", type=int, default=257)
    parser.add_argument("--case", type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=LAUNCHES)
    args = parser.parse_args()
    fixtures = HOLDOUT_FIXTURES if args.holdout else FIXTURES
    if (args.out is None) == (args.profile is None) or (args.profile and args.case is None):
        parser.error("select --out or --case with --profile")
    if args.case is not None and not 0 <= args.case < len(fixtures):
        parser.error("select a case in the chosen fixture set")
    if not 1 <= args.width <= 1024:
        parser.error("select a feature width between 1 and 1024")

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = random.Random(args.seed)
    cases = range(len(fixtures)) if args.case is None else (args.case,)
    results = []
    pitch = triton.cdiv(args.width, 16) * 16
    for case in cases:
        name = fixtures[case]
        offsets, cols, shape = pattern_fixture(name, args.matrix_dir, args.seed)
        plan = make_hybrid_plan(offsets, cols, shape, minimum=64, panel_columns=True, compact_mapping=True,
                                bucket_tiles=True, tail_order="csr", compact_tail=True).to("cuda")
        a, b = (torch.randn((n, args.width), device="cuda", dtype=torch.bfloat16) for n in shape)
        ap, bp = (torch.empty((n, pitch), device="cuda", dtype=torch.bfloat16)[:, :args.width] for n in shape)
        ap.copy_(a)
        bp.copy_(b)
        if args.profile:
            run = call_for_layout(a, b, ap, bp, plan, *LAUNCHES[args.profile])
            run()
            torch.cuda.synchronize()
            profile(run, True)
            return

        row_ids = torch.arange(shape[0], dtype=torch.int64).repeat_interleave(offsets.diff()).cuda()
        expected = reference(a, b, row_ids, cols.cuda())
        tail_mask = torch.ones(plan.nnz, dtype=torch.bool, device=a.device)
        if plan.destinations.numel():
            tail_mask.fill_(False)
            tail_mask[plan.destinations.long()] = True
        dense_mask = ~tail_mask

        def check(actual, target):
            torch.testing.assert_close(actual[tail_mask], target[tail_mask], atol=3e-5, rtol=2e-5)
            torch.testing.assert_close(actual[dense_mask], target[dense_mask],
                                       atol=6e-5 if args.width > 512 else 3e-5, rtol=2e-5)

        calls = {method: call_for_layout(a, b, ap, bp, plan, *options) for method, options in LAUNCHES.items()}
        graphs, outputs, errors = {}, {}, {}
        for method, run in calls.items():
            out = run()
            check(out, expected)
            errors[method] = (out - expected).abs().max().item()
            graphs[method], outputs[method] = capture(lambda: repeat(run, CALLS))
        a.neg_()
        ap.neg_()
        for method, graph in graphs.items():
            outputs[method].fill_(float("nan"))
            graph.replay()
            check(outputs[method], -expected)
        torch.cuda.synchronize()
        methods = list(calls)
        samples = {method: [] for method in methods}
        for _ in range(9):
            rng.shuffle(methods)
            for method in methods:
                samples[method].append(timed_replay(graphs[method], CALLS))
        for method, values in samples.items():
            layout, split, edges, warps = LAUNCHES[method]
            row_pitch = args.width if layout in ("contiguous", "unpack") else pitch
            staging_bytes = {
                "query-copy": ap.untyped_storage().nbytes(),
                "both-copy": ap.untyped_storage().nbytes() + bp.untyped_storage().nbytes(),
                "unpack": a.nbytes + b.nbytes,
            }.get(layout, 0)
            results.append(dict(matrix=name, m=shape[0], n=shape[1], width=args.width, seed=args.seed,
                                nnz=plan.nnz, tiles=len(plan.blocks), simt_edges=len(plan.tail_rows),
                                method=method, layout=layout, split=split, edges=edges, warps=warps,
                                pitch=row_pitch, plan_bytes=plan.nbytes, staging_bytes=staging_bytes,
                                max_abs_error=errors[method], graph_us=median(values),
                                rounds_us=" ".join(f"{value:.5f}" for value in values)))
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
