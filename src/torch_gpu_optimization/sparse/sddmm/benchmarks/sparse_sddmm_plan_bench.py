"""Benchmark direct and post-transform construction of identical SDDMM plans."""

import argparse
import csv
import random
import statistics
import tracemalloc
from time import perf_counter_ns

import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import compact_tile_mapping, make_hybrid_plan, make_row_pairs, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench import check_edges, make_mask
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def assert_same_plan(actual, expected):
    assert (actual.shape, actual.nnz) == (expected.shape, expected.nnz)
    for actual_field, expected_field in zip(actual[2:], expected[2:], strict=True):
        if expected_field is None:
            assert actual_field is None
        else:
            assert actual_field.dtype == expected_field.dtype
            assert torch.equal(actual_field, expected_field)


def median_plan_costs(methods, seed):
    samples = {name: [] for name in methods}
    names = list(methods)
    order = random.Random(seed)
    for _ in range(7):
        order.shuffle(names)
        for name in names:
            fn = methods[name]
            begin = perf_counter_ns()
            plan = fn()
            samples[name].append((perf_counter_ns() - begin) / 1000)
            del plan
    return samples


def traced_peak(fn):
    tracemalloc.start()
    try:
        output = fn()
        return output.nbytes, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def make_builders(offsets, cols, shape, **kwargs):
    def direct():
        return make_hybrid_plan(offsets, cols, shape, compact_mapping=True, **kwargs)

    def post():
        return compact_tile_mapping(make_hybrid_plan(offsets, cols, shape, **kwargs))

    return {"direct": direct, "post": post}


def make_grouping_builders(offsets, cols, shape, **kwargs):
    def sorted_tiles():
        return make_hybrid_plan(offsets, cols, shape, compact_mapping=True, **kwargs)

    def bucketed_tiles():
        return make_hybrid_plan(offsets, cols, shape, compact_mapping=True, bucket_tiles=True, **kwargs)

    return {"sort": sorted_tiles, "bucket": bucketed_tiles}


def validate():
    check_edges()
    for size in (35, 131):
        for pattern in ("band", "partial-tiles", "uneven"):
            offsets, cols = make_mask(size, pattern, 43)
            # Shift odd rectangular key indices and exercise both supported orders.
            for tail in ("tile", "csr"):
                for permutation in (None, torch.randperm(size + 3).int()):
                    methods = make_builders(offsets, cols + 2, (size, size + 3),
                                            minimum=32, tail_order=tail, col_order=permutation)
                    direct, post = methods["direct"](), methods["post"]()
                    assert_same_plan(direct, post)
                    methods = make_grouping_builders(offsets, cols + 2, (size, size + 3),
                                                     minimum=32, tail_order=tail, col_order=permutation)
                    bucket = methods["bucket"]()
                    assert_same_plan(bucket, direct)
                    groups = make_row_pairs(direct, max_tiles=4).cuda()
                    d, p = bucket.to("cuda"), post.to("cuda")
                    a = torch.randn(size, 73, device="cuda", dtype=torch.float16)
                    b = torch.randn(size + 3, 73, device="cuda", dtype=torch.float16)
                    fn = lambda: sampled_dot_hybrid(a, b, d, pairs=groups)
                    fn()
                    graph, actual = capture(fn)
                    b.neg_()
                    graph.replay()
                    expected = sampled_dot_hybrid(a, b, p, pairs=groups)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    # Column permutation creates ascending physical gaps in both cases.
    # The gaps only interrupt the CSR slot run when those columns have edges.
    evens = torch.arange(0, 32, 2, dtype=torch.int32)
    odds = evens + 1
    order = torch.cat((evens, odds))
    for keys, width in ((evens, 16), (torch.arange(32, dtype=torch.int32), 256)):
        offsets = torch.arange(17, dtype=torch.int32) * keys.numel()
        methods = make_builders(offsets, keys.repeat(16), (16, 32), col_order=order)
        direct, post = methods["direct"](), methods["post"]()
        assert_same_plan(direct, post)
        assert direct.mapping.shape[1] == width
    # Too many possible tiles for two CSR entries: input must take the sorted fallback.
    offsets = torch.cat((torch.tensor([0], dtype=torch.int32),
                         torch.ones(1023, dtype=torch.int32), torch.tensor([2], dtype=torch.int32)))
    cols = torch.tensor([0, 1023], dtype=torch.int32)
    methods = make_grouping_builders(offsets, cols, (1024, 1024), minimum=1)
    assert_same_plan(methods["bucket"](), methods["sort"]())
    diagonal = torch.arange(16, dtype=torch.int32)
    methods = make_grouping_builders(torch.arange(17, dtype=torch.int32), diagonal, (16, 16))
    bucket = methods["bucket"]()
    assert bucket.blocks.numel() == 0 and bucket.tail_rows.numel() == 16
    assert_same_plan(bucket, methods["sort"]())
    print("Passed exact direct, post-transform and bucketed plan checks and changed-input CUDA Graph parity.")


def profile(method, size, seed):
    offsets, cols = make_mask(size, "band", seed)
    build = make_grouping_builders if method in ("sort", "bucket") else make_builders
    plan = build(offsets, cols, (size, size))[method]()
    groups = make_row_pairs(plan, max_tiles=4).cuda()
    plan = plan.to("cuda")
    a, b = (torch.randn(size, 128, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    sampled_dot_hybrid(a, b, plan, pairs=groups)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for _ in range(32):
            sampled_dot_hybrid(a, b, plan, pairs=groups)
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--profile", choices=("direct", "post", "sort", "bucket"))
    parser.add_argument("--grouping", action="store_true")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    if sum((args.out is not None, args.profile is not None, args.validate)) != 1:
        parser.error("select exactly one of --out, --profile or --validate")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.validate:
        validate()
        return
    if args.profile:
        profile(args.profile, args.size, args.seed)
        return
    rows = []
    for pattern in ("band", "partial-tiles", "mixed", "reversed-band"):
        reversed_columns = pattern == "reversed-band"
        offsets, cols = make_mask(args.size, "band" if reversed_columns else pattern, args.seed)
        order = torch.arange(args.size - 1, -1, -1, dtype=torch.int32) if reversed_columns else None
        builders = make_grouping_builders if args.grouping else make_builders
        methods = builders(offsets, cols, (args.size, args.size), col_order=order)
        actual, expected = (fn() for fn in methods.values())
        assert_same_plan(actual, expected)
        del actual, expected
        samples = median_plan_costs(methods, args.seed)
        for name, fn in methods.items():
            plan_bytes, peak = traced_peak(fn)
            tile_grid = ((args.size + 15) // 16) ** 2
            rows.append(dict(size=args.size, seed=args.seed, pattern=pattern, method=name, nnz=cols.numel(),
                             tile_grid=tile_grid, used_buckets=(name == "bucket" and 0 < tile_grid <= cols.numel()),
                             plan_bytes=plan_bytes, traced_peak_bytes=peak,
                             build_us=statistics.median(samples[name]),
                             rounds_us=" ".join(f"{v:.3f}" for v in samples[name])))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
