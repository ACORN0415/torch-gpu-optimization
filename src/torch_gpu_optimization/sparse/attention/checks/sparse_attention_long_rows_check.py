"""Check CSR attention rows above 1,024 entries and the vectorized mask planners.

Attention and softmax outputs are compared with an FP64 reference, first in a
direct call and then in a CUDA Graph replay after the inputs change. The
planners are compared element by element with the host loops they replace.
"""

from functools import partial
from itertools import product
from pathlib import Path
import tempfile

import numpy as np
import torch
import triton

from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.attention.sparse_attention_plan_cache import cached_attention_window_plan
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import (
    csr_row_softmax, make_attention_edge_slots, make_row_buckets, sampled_csr_attention,
    sampled_csr_attention_banded, sampled_csr_softmax, sampled_csr_softmax_bucketed,
)
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import sampled_dot_csr


def capture(run):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = run()
    return graph, output


def reference(q, k, v, degrees, cols):
    """FP64 probabilities in CSR order and FP64 attention rows; empty rows are zero."""
    count = len(degrees)
    rows = torch.arange(count, device=q.device).repeat_interleave(degrees)
    logits = (q[rows].double() * k[cols].double()).sum(dim=1) * (q.shape[1] ** -0.5)
    maxima = torch.full((count,), -torch.inf, dtype=torch.float64, device=q.device)
    maxima.scatter_reduce_(0, rows, logits, "amax")
    weights = (logits - maxima[rows]).exp()
    mass = torch.zeros(count, dtype=torch.float64, device=q.device).index_add_(0, rows, weights)
    probability = weights / mass[rows]
    out = torch.zeros((count, v.shape[1]), dtype=torch.float64, device=q.device)
    out.index_add_(0, rows, probability[:, None] * v[cols].double())
    return probability.float(), out.float()


def check_replay(run, q, k, v, offsets, cols, *, logits=False, out_dtype=torch.float32):
    def expected():
        return reference(q, k, v, offsets.diff(), cols.long())[0 if logits else 1]

    tolerance = dict(atol=4e-5, rtol=3e-5) if out_dtype == torch.float32 else dict(atol=0.004, rtol=0.008)
    torch.testing.assert_close(run().float(), expected(), **tolerance)
    graph, output = capture(run)
    q.mul_(-0.5)
    k.mul_(0.5)
    v.mul_(0.5)
    output.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(output.float(), expected(), **tolerance)
    q.mul_(-2)
    k.mul_(2)
    v.mul_(2)


def random_csr(degrees, keys, generator):
    """Sorted distinct columns per row for the given degrees."""
    rows = []
    for degree in degrees:
        rows.append(torch.randperm(keys, generator=generator)[:degree].sort().values.int())
    offsets = torch.tensor((0, *degrees), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return offsets, torch.cat(rows) if rows else torch.empty(0, dtype=torch.int32)


def features(rows, width, dtype, generator):
    return torch.randn((rows, width), device="cuda", generator=generator).mul_(0.5).to(dtype)


def loop_row_buckets(offsets):
    """The band construction this change replaces, valid up to degree 1,024."""
    degrees = offsets.diff()
    max_degree = degrees.max().item() if degrees.numel() else 0
    maximum_tile = triton.next_power_of_2(max(1, max_degree))
    left = begin = 0
    bands, groups = [], []
    for tile in (4, 8, 16, 32, 64, 128, 256, 512, 1024):
        tile = min(tile, maximum_tile)
        rows = torch.nonzero((degrees > left) & (degrees <= tile), as_tuple=True)[0].int()
        if rows.numel():
            bands.append((tile, begin, rows.numel()))
            groups.append(rows)
            begin += rows.numel()
        if tile == maximum_tile:
            break
        left = tile
    return max_degree, torch.cat(groups) if groups else torch.empty(0, dtype=torch.int32), tuple(bands)


def loop_window_plan(offsets, columns, shape, *, minimum=128, key_tile=32, adaptive_keys=False, compact_keys=False):
    """The per-window host loop this change replaces."""
    m, _ = shape
    bounds, indices = offsets.numpy(), columns.numpy()
    degree = np.diff(bounds)
    rows = np.repeat(np.arange(m, dtype=np.int32), degree)
    keep = np.ones(len(indices), dtype=bool)
    empty_rows = degree == 0
    groups = {size: ([], [], []) for size in (32, 64, 128) if size <= key_tile}
    for start in range(0, m - 15, 16):
        begin, end = bounds[start], bounds[start + 16]
        if end - begin < minimum:
            continue
        local_keys = indices[begin:end]
        unique = np.unique(local_keys)
        if len(unique) > key_tile:
            continue
        size = max(32, triton.next_power_of_2(len(unique))) if adaptive_keys else key_tile
        starts, keys, masks = groups[size]
        col = np.full(size, -1, dtype=np.int32)
        col[:len(unique)] = unique
        inverse = np.searchsorted(unique, local_keys)
        bits = np.zeros((16, size // 32), dtype=np.uint32)
        np.bitwise_or.at(bits, (rows[begin:end] - start, inverse // 32),
                         np.left_shift(np.uint32(1), (inverse % 32).astype(np.uint32)))
        starts.append(start)
        keys.append(col)
        masks.append(bits.view(np.int32))
        degree[start:start + 16] = 0
        empty_rows[start:start + 16] = False
        keep[begin:end] = False
    tile_groups, starts, keys, masks = [], [], [], []
    for size, (group_starts, group_keys, group_masks) in groups.items():
        if group_starts:
            tile_groups.append((size, len(group_starts), len(starts), sum(col.size for col in keys)))
            starts.extend(group_starts)
            keys.extend(group_keys)
            masks.extend(group_masks)
    flat_keys = np.concatenate(keys) if keys else np.empty(0, dtype=np.int32)
    if compact_keys and flat_keys.max(initial=-1) <= np.iinfo(np.int16).max:
        flat_keys = flat_keys.astype(np.int16)
    flat_masks = np.concatenate([bits.ravel() for bits in masks]) if masks else np.empty(0, dtype=np.int32)
    return dict(
        covered_edges=int((~keep).sum()), tile_groups=tuple(tile_groups),
        starts=torch.tensor(starts, dtype=torch.int32), columns=torch.from_numpy(flat_keys),
        masks=torch.from_numpy(flat_masks),
        offsets=torch.from_numpy(np.concatenate(([0], np.cumsum(degree))).astype(np.int32)),
        remaining=torch.from_numpy(indices[keep]),
        empty_rows=torch.from_numpy(np.flatnonzero(empty_rows).astype(np.int32)),
    )


def same(left, right):
    assert left.dtype == right.dtype and left.shape == right.shape and torch.equal(left.cpu(), right.cpu())


def check_planners(generator):
    """Vectorized plans equal the loop plans on the host and on CUDA."""
    cases = 0
    fixtures = []
    for rows, keys, low, high in ((0, 5, 0, 1), (7, 9, 0, 6), (16, 20, 8, 21), (163, 40, 0, 33),
                                  (400, 96, 0, 20), (331, 257, 0, 140), (96, 40000, 4, 12)):
        degrees = torch.randint(low, high, (rows,), generator=generator).tolist()
        fixtures.append((*random_csr(degrees, keys, generator), (rows, keys)))
    # Dense blocks: consecutive rows draw from a shared pool of at most 24, 60 or 120 keys.
    for pool in (24, 60, 120):
        rows = []
        for window in range(12):
            base = torch.randperm(600, generator=generator)[:pool]
            for _ in range(16):
                size = int(torch.randint(0, min(pool, 40) + 1, (1,), generator=generator))
                rows.append(base[torch.randperm(pool, generator=generator)[:size]].sort().values.int())
        rows += [torch.arange(3, dtype=torch.int32)] * 5
        offsets = torch.tensor((0, *(row.numel() for row in rows)), dtype=torch.int32).cumsum(0, dtype=torch.int32)
        fixtures.append((offsets, torch.cat(rows), (len(rows), 600)))
    for offsets, columns, shape in fixtures:
        max_degree, row_ids, bands = loop_row_buckets(offsets)
        for device in ("cpu", "cuda"):
            plan = make_row_buckets(offsets.to(device))
            assert (plan.max_degree, plan.bands, plan.long_count) == (max_degree, bands, 0)
            assert plan.row_ids.device.type == device
            same(plan.row_ids, row_ids)
            cases += 1
        for minimum, key_tile, adaptive, compact in product((1, 48, 128), (32, 64, 128), (False, True), (False, True)):
            options = dict(minimum=minimum, key_tile=key_tile, adaptive_keys=adaptive, compact_keys=compact)
            expected = loop_window_plan(offsets, columns, shape, **options)
            for device in ("cpu", "cuda"):
                plan = make_attention_window_plan(offsets.to(device), columns.to(device), shape, **options)
                assert plan.covered_edges == expected["covered_edges"]
                assert plan.tile_groups == expected["tile_groups"], (plan.tile_groups, expected["tile_groups"])
                for name in ("starts", "columns", "masks", "offsets", "remaining", "empty_rows"):
                    same(getattr(plan, name), expected[name])
                _, row_ids, bands = loop_row_buckets(expected["offsets"])
                assert plan.buckets.bands == bands
                same(plan.buckets.row_ids, row_ids)
                cases += 1
    assert any(loop_window_plan(*fixture, minimum=48, key_tile=128, adaptive_keys=True)["tile_groups"]
               for fixture in fixtures)
    for bad_columns in (torch.tensor((1, 1, 2), dtype=torch.int32), torch.tensor((2, 1, 0), dtype=torch.int32),
                        torch.tensor((0, 1, 9), dtype=torch.int32)):
        try:
            make_attention_window_plan(torch.tensor((0, 3), dtype=torch.int32), bad_columns, (1, 4))
        except ValueError:
            continue
        raise AssertionError("Invalid CSR columns were accepted")
    return cases


def check_long_plan():
    degrees = (0, 3, 1024, 1025, 0, 2048, 2049, 5, 4097)
    offsets = torch.tensor((0, *degrees), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    for chunk, device in product((128, 512, 4096), ("cpu", "cuda")):
        plan = make_row_buckets(offsets.to(device), long_chunk=chunk)
        assert plan.max_degree == 4097 and plan.long_count == 4 and plan.long_chunk == chunk
        assert plan.bands == ((4, 0, 1), (8, 1, 1), (1024, 2, 1)) and plan.banded_count == 3
        assert plan.row_ids.tolist() == [1, 7, 2, 3, 5, 6, 8]
        counts = [-(-degree // chunk) for degree in (1025, 2048, 2049, 4097)]
        first = np.concatenate(([0], np.cumsum(counts))).tolist()
        owners = np.repeat(np.arange(4), counts).tolist()
        assert plan.long_slots.tolist() == first + owners
        assert plan.empty_rows.tolist() == [0, 4] and plan.empty_rows.dtype == torch.int32
        assert make_row_buckets(offsets.to(device), list_empty_rows=False).empty_rows is None
        moved = plan.to("cuda")
        assert moved.long_slots.is_cuda and moved.empty_rows.is_cuda
    try:
        make_row_buckets(offsets, long_chunk=100)
    except ValueError:
        pass
    else:
        raise AssertionError("An unsupported long-row chunk was accepted")
    return 6


def check_attention(generator, cuda_generator):
    """Long, banded and empty rows in one mask across dispatch paths, dtypes and chunk sizes."""
    degrees = (0, 1500, 3, 1024, 1025, 0, 40, 2048, 17, 513, 4097, 1, 300, 0, 2600, 9)
    keys = 4200
    offsets_cpu, cols_cpu = random_csr(degrees, keys, generator)
    offsets, cols = offsets_cpu.cuda(), cols_cpu.cuda()
    cases = 0
    for chunk in (128, 256, 4096):
        plan_cpu = make_row_buckets(offsets_cpu, long_chunk=chunk)
        plan = plan_cpu.to("cuda")
        compact = make_attention_edge_slots(offsets_cpu, plan_cpu, 32, 32).to("cuda")
        empty_rows = torch.nonzero(offsets.diff() == 0, as_tuple=True)[0].int()
        for dtype, (width, value_width) in product((torch.float16, torch.bfloat16, torch.float32),
                                                   ((16, 8), (33, 19), (64, 64))):
            if chunk != 256 and (dtype != torch.bfloat16 or width != 33):
                continue
            q = features(len(degrees), width, dtype, cuda_generator)
            k = features(keys, width, dtype, cuda_generator)
            v = features(keys, value_width, torch.float32 if dtype == torch.float32 else torch.bfloat16, cuda_generator)
            attention = partial(sampled_csr_attention, q, k, v, offsets, cols, plan)
            for options in ({}, {"empty_rows": empty_rows}, {"block_qk": 16, "split_degree": 32},
                            {"rows_per_cta": 4, "pack_degree": 32, "block_qk": 16},
                            {"block_qk": 16, "online_edges": 32, "rows_per_cta": 4, "empty_rows": empty_rows},
                            {"block_qk": 16, "online_edges": 32, "parallel_edges": True},
                            {"block_qk": 16, "online_edges": 32, "parallel_edges": True, "edge_slots": compact},
                            {"output_dtype": torch.bfloat16}):
                out_dtype = options.get("output_dtype", torch.float32)
                check_replay(partial(attention, **options), q, k, v, offsets, cols, out_dtype=out_dtype)
                out = torch.full((len(degrees), value_width), float("nan"), device="cuda", dtype=out_dtype)
                assert attention(out=out, **options) is out
                torch.testing.assert_close(out, attention(**options), atol=0, rtol=0)
                cases += 2
            banded = partial(sampled_csr_attention_banded, q, k, v, offsets, cols, plan)
            # Without a list of empty rows the output is cleared before the launches.
            unlisted = plan._replace(empty_rows=None)
            check_replay(partial(sampled_csr_attention_banded, q, k, v, offsets, cols, unlisted),
                         q, k, v, offsets, cols)
            for options in ({}, {"empty_rows": empty_rows}, {"whole_degree": 16, "pack_degree": 4, "stream_edges": 64},
                            {"merge_streams": True, "empty_rows": empty_rows}, {"merge_streams": False},
                            {"whole_degree": 128, "pack_degree": 32, "whole_warps": 2, "stream_warps": 4,
                             "long_edges": 32, "long_qk": 16, "long_warps": 4, "empty_rows": empty_rows},
                            {"output_dtype": torch.bfloat16, "empty_rows": empty_rows}):
                out_dtype = options.get("output_dtype", torch.float32)
                check_replay(partial(banded, **options), q, k, v, offsets, cols, out_dtype=out_dtype)
                out = torch.full((len(degrees), value_width), float("nan"), device="cuda", dtype=out_dtype)
                assert banded(out=out, **options) is out
                torch.testing.assert_close(out, banded(**options), atol=0, rtol=0)
                cases += 2
            check_replay(partial(sampled_csr_softmax, q, k, offsets, cols, 4097),
                         q, k, v, offsets, cols, logits=True)
            for options in ({}, {"one_tile": True}, {"single_launch": True}):
                run = partial(sampled_csr_softmax_bucketed, q, k, offsets, cols, plan, **options)
                check_replay(run, q, k, v, offsets, cols, logits=True)
            scale = width ** -0.5
            run = lambda: csr_row_softmax(sampled_dot_csr(q, k, offsets, cols), offsets, 4097, scale=scale)  # noqa: E731
            check_replay(run, q, k, v, offsets, cols, logits=True)
            cases += 5
    # A value width above the long-row tile takes the two-pass route for the whole mask.
    plan = make_row_buckets(offsets_cpu).to("cuda")
    q, k = (features(rows, 24, torch.bfloat16, cuda_generator) for rows in (len(degrees), keys))
    wide = features(keys, 1100, torch.bfloat16, cuda_generator)
    check_replay(partial(sampled_csr_attention, q, k, wide, offsets, cols, plan), q, k, wide, offsets, cols)
    # Only long rows, and only one of them.
    for only in ((1025,), (3000, 1026, 5000)):
        offsets_cpu, cols_cpu = random_csr(only, 5000, generator)
        plan = make_row_buckets(offsets_cpu).to("cuda")
        assert not plan.bands and plan.long_count == len(only)
        q = features(len(only), 33, torch.bfloat16, cuda_generator)
        k, v = (features(5000, size, torch.bfloat16, cuda_generator) for size in (33, 19))
        for options in ({}, {"online_edges": 32, "block_qk": 16, "rows_per_cta": 4}):
            check_replay(partial(sampled_csr_attention, q, k, v, offsets_cpu.cuda(), cols_cpu.cuda(), plan, **options),
                         q, k, v, offsets_cpu.cuda(), cols_cpu.cuda())
        check_replay(partial(sampled_csr_attention_banded, q, k, v, offsets_cpu.cuda(), cols_cpu.cuda(), plan),
                     q, k, v, offsets_cpu.cuda(), cols_cpu.cuda())
    # Banded entry point on masks without long rows, with empty rows listed or not, and a wide value.
    for degrees_short, width, value_width in (((0, 3, 70, 0, 9, 600, 33, 1, 0, 130), 40, 24),
                                              ((5, 0, 0), 16, 8), ((0, 0), 8, 8), ((12, 100), 64, 600)):
        offsets_cpu, cols_cpu = random_csr(degrees_short, 700, generator)
        offsets, cols = offsets_cpu.cuda(), cols_cpu.cuda()
        plan = make_row_buckets(offsets)
        q = features(len(degrees_short), width, torch.bfloat16, cuda_generator)
        k, v = (features(700, size, torch.bfloat16, cuda_generator) for size in (width, value_width))
        empty_rows = torch.nonzero(offsets.diff() == 0, as_tuple=True)[0].int()
        for options in ({}, {"empty_rows": empty_rows}, {"empty_rows": empty_rows, "merge_streams": True}):
            check_replay(partial(sampled_csr_attention_banded, q, k, v, offsets, cols, plan, **options),
                         q, k, v, offsets, cols)
    return cases + 20


def check_hybrid(generator, cuda_generator):
    """Tensor Core windows next to long residual rows, through every plan transport."""
    window = [torch.arange(32, dtype=torch.int32)] * 16
    tail_degrees = (1300, 0, 7, 2500, 64, 1024, 3, 1025)
    tail_offsets, tail_cols = random_csr(tail_degrees, 3000, generator)
    rows = window + list(tail_cols.split(list(tail_degrees)))
    offsets_cpu = torch.tensor((0, *(row.numel() for row in rows)), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    cols_cpu = torch.cat(rows)
    shape = (len(rows), 3000)
    cpu_plan = make_attention_window_plan(offsets_cpu, cols_cpu, shape)
    assert cpu_plan.starts.numel() == 1 and cpu_plan.buckets.long_count == 3
    cuda_plan = make_attention_window_plan(offsets_cpu.cuda(), cols_cpu.cuda(), shape)
    with tempfile.TemporaryDirectory() as directory:
        first = cached_attention_window_plan(offsets_cpu, cols_cpu, shape, cache_dir=Path(directory))
        cached = cached_attention_window_plan(offsets_cpu, cols_cpu, shape, cache_dir=Path(directory))
    plans = dict(moved=cpu_plan.to("cuda"), packed=cpu_plan.to("cuda", packed=True), device=cuda_plan,
                 cached=cached.to("cuda"))
    for plan in (first, cached, cuda_plan):
        assert plan.buckets[:3] == cpu_plan.buckets[:3] and plan.buckets.bands == cpu_plan.buckets.bands
        assert (plan.buckets.long_count, plan.buckets.long_chunk) == (3, 256)
        for left, right in zip(plan._tensors(), cpu_plan._tensors(), strict=True):
            same(left, right)
    q = features(shape[0], 33, torch.bfloat16, cuda_generator)
    k, v = (features(shape[1], size, torch.bfloat16, cuda_generator) for size in (33, 19))
    offsets, cols = offsets_cpu.cuda(), cols_cpu.cuda()
    cases = 0
    for (name, plan), one_grid, schedule in product(plans.items(), (False, True), ("auto", "whole", "online")):
        if name != "moved" and schedule != "online":
            continue
        run = partial(sampled_csr_attention_hybrid, q, k, v, plan, single_launch=one_grid, remainder_schedule=schedule)
        check_replay(run, q, k, v, offsets, cols)
        cases += 1
    run = partial(sampled_csr_attention_hybrid, q, k, v, plans["moved"], single_launch=True,
                  remainder_schedule="online", heavy_first_degree=128, output_dtype=torch.bfloat16)
    check_replay(run, q, k, v, offsets, cols, out_dtype=torch.bfloat16)
    return cases + 1


@torch.inference_mode()
def main():
    generator = torch.Generator().manual_seed(1238)
    cuda_generator = torch.Generator(device="cuda").manual_seed(9444)
    planner_cases = check_planners(generator)
    long_plans = check_long_plan()
    attention_cases = check_attention(generator, cuda_generator)
    hybrid_cases = check_hybrid(generator, cuda_generator)
    print(f"{planner_cases} planner equivalence cases, {long_plans} long-row plans, "
          f"{attention_cases} long-row attention and softmax cases and {hybrid_cases} hybrid cases passed")


if __name__ == "__main__":
    main()
