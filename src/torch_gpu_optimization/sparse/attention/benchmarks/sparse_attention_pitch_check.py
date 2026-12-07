"""Check independent Q/K/V row pitches across CSR attention dispatch paths."""

from functools import partial

import torch

from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import (
    make_attention_edge_slots, make_row_buckets, sampled_csr_attention, sampled_csr_softmax,
    sampled_csr_softmax_bucketed,
)
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def pitched(rows, width, pitch, offset, dtype):
    backing = torch.full((rows, pitch), float("nan"), device="cuda", dtype=dtype)
    view = backing[:, offset:offset + width]
    return view.normal_(std=0.5)


def reference(q, k, v, degrees, cols):
    rows = torch.arange(len(degrees), device=q.device).repeat_interleave(degrees)
    logits = (q[rows].double() * k[cols].double()).sum(dim=1) * (q.shape[1] ** -0.5)
    maxima = torch.segment_reduce(logits, "max", lengths=degrees)
    exp = (logits - maxima[rows]).exp()
    sum_exp = torch.segment_reduce(exp, "sum", lengths=degrees)
    probability = exp / sum_exp[rows]
    weighted = torch.segment_reduce(probability[:, None] * v[cols].double(), "sum", lengths=degrees)
    return probability.float(), weighted.float()


def check_replay(fn, q, k, v, offsets, cols, *, logits=False):
    def expected():
        return reference(q, k, v, offsets.diff(), cols.long())[0 if logits else 1]

    torch.testing.assert_close(fn(), expected(), atol=4e-5, rtol=3e-5)
    graph, output = capture(fn)
    q.mul_(-0.5)
    k.mul_(0.5)
    v.mul_(0.5)
    output.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(output, expected(), atol=4e-5, rtol=3e-5)
    q.mul_(-2)
    k.mul_(2)
    v.mul_(2)


def check_reordered_grid(q, k, v, plan, schedule, cutoff, placement, *, short_qk_tile=None):
    identity = partial(sampled_csr_attention_hybrid, q, k, v, plan,
                       single_launch=True, remainder_schedule=schedule, short_qk_tile=short_qk_tile)
    reordered = partial(identity, heavy_first_degree=cutoff, heavy_placement=placement)
    torch.testing.assert_close(reordered().view(torch.int32), identity().view(torch.int32), atol=0, rtol=0)
    graph, output = capture(reordered)
    q.neg_()
    v.mul_(0.5)
    output.fill_(float('nan'))
    graph.replay()
    torch.testing.assert_close(output.view(torch.int32), identity().view(torch.int32), atol=0, rtol=0)
    q.neg_()
    v.mul_(2)


@torch.inference_mode()
def main():
    torch.manual_seed(41)
    offsets_cpu = torch.tensor((0, 0, 1, 6, 70, 583, 583), dtype=torch.int32)
    offsets = offsets_cpu.cuda()
    cols = torch.arange(583, device="cuda", dtype=torch.int32) % 97
    sizes = (len(offsets_cpu) - 1, 97)
    row_plan_cpu = make_row_buckets(offsets_cpu)
    plan = row_plan_cpu.to("cuda")
    compact = make_attention_edge_slots(offsets_cpu, row_plan_cpu, 32, 32).to("cuda")
    short_offsets = offsets[:5]
    short_cols = cols[:70]
    short_plan = make_row_buckets(offsets_cpu[:5]).to("cuda")
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        q = pitched(sizes[0], 79, 96, 3, dtype)
        k = pitched(sizes[1], 79, 112, 7, dtype)
        values = pitched(sizes[1], 19, 40, 5, torch.float32 if dtype == torch.float32 else torch.bfloat16)
        attention = partial(sampled_csr_attention, q, k, values, offsets, cols, plan)
        for options in ({}, {"block_qk": 16, "split_degree": 32},
                        {"rows_per_cta": 4, "block_qk": 16},
                        {"block_qk": 16, "online_edges": 32},
                        {"block_qk": 16, "online_edges": 32, "parallel_edges": True},
                        {"block_qk": 16, "online_edges": 32, "parallel_edges": True, "edge_slots": compact}):
            check_replay(partial(attention, **options), q, k, values, offsets, cols)
        check_replay(partial(sampled_csr_softmax, q, k, offsets, cols, 513),
                     q, k, values, offsets, cols, logits=True)
        check_replay(partial(sampled_csr_softmax_bucketed, q, k, offsets, cols, plan, single_launch=True),
                     q, k, values, offsets, cols, logits=True)
        short_q = q[:len(short_offsets) - 1]
        check_replay(partial(sampled_csr_softmax, short_q, k, short_offsets, short_cols, 64),
                     short_q, k, values, short_offsets, short_cols, logits=True)
        for options in ({}, {"one_tile": True}, {"single_launch": True}):
            run = partial(sampled_csr_softmax_bucketed, short_q, k, short_offsets, short_cols, short_plan, **options)
            check_replay(run, short_q, k, values, short_offsets, short_cols, logits=True)

    lengths = torch.tensor([0] + [32] * 15 + [3], dtype=torch.int32)
    offsets_cpu = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32)))
    cols_cpu = torch.cat((torch.arange(32, dtype=torch.int32).repeat(15), torch.tensor([0, 2, 31], dtype=torch.int32)))
    q = pitched(17, 33, 48, 2, torch.bfloat16)
    k = pitched(32, 33, 64, 3, torch.bfloat16)
    values = pitched(32, 19, 48, 9, torch.bfloat16)
    window = make_attention_window_plan(offsets_cpu, cols_cpu, (17, 32)).to("cuda")
    assert window.starts.numel() == 1 and window.remaining.numel() == 3
    for tile in (16, 32, 64):
        for one_grid in (False, True):
            run = partial(sampled_csr_attention_hybrid, q, k, values, window,
                          qk_tile=tile, single_launch=one_grid)
            check_replay(run, q, k, values, offsets_cpu.cuda(), cols_cpu.cuda())
    lengths = torch.tensor([0] + [24] * 15 + [3], dtype=torch.int32)
    masked_offsets = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))
    masked_cols = torch.cat((torch.arange(24, dtype=torch.int32).repeat(15), cols_cpu[-3:]))
    masked = make_attention_window_plan(masked_offsets, masked_cols, (17, 32)).to("cuda")
    assert masked.starts.numel() == 1 and (masked.columns == -1).any()
    for tile in (16, 32, 64):
        for one_grid in (False, True):
            run = partial(sampled_csr_attention_hybrid, q, k, values, masked,
                          qk_tile=tile, single_launch=one_grid, peel_qk=True)
            check_replay(run, q, k, values, masked_offsets.cuda(), masked_cols.cuda())
    long_lengths = torch.tensor([0] + [24] * 15 + [513, 0], dtype=torch.int32)
    long_offsets = torch.cat((long_lengths.new_zeros(1), long_lengths.cumsum(0, dtype=torch.int32)))
    long_cols = torch.cat((torch.arange(24, dtype=torch.int32).repeat(15), torch.arange(513, dtype=torch.int32)))
    long_cpu = make_attention_window_plan(long_offsets, long_cols, (18, 513))
    assert long_cpu.starts.numel() == 1 and long_cpu.buckets.max_degree == 513
    long_plan = long_cpu.to("cuda")
    long_q = pitched(18, 33, 48, 2, torch.bfloat16)
    long_k = pitched(513, 33, 64, 3, torch.bfloat16)
    long_v = pitched(513, 19, 64, 11, torch.bfloat16)
    for schedule in ("auto", "whole", "online"):
        for one_grid in (False, True):
            run = partial(sampled_csr_attention_hybrid, long_q, long_k, long_v, long_plan,
                          single_launch=one_grid, remainder_schedule=schedule)
            check_replay(run, long_q, long_k, long_v, long_offsets.cuda(), long_cols.cuda())
    limit_lengths = long_lengths.clone()
    limit_lengths[16] = 504
    limit_offsets = torch.cat((limit_lengths.new_zeros(1), limit_lengths.cumsum(0, dtype=torch.int32)))
    limit_cols = long_cols[:int(limit_offsets[-1])]
    limit_plan = make_attention_window_plan(limit_offsets, limit_cols, (18, 513)).to("cuda")
    assert limit_plan.buckets.max_degree == 504
    for one_grid in (False, True):
        run = partial(sampled_csr_attention_hybrid, long_q, long_k, long_v, limit_plan,
                      single_launch=one_grid)
        check_replay(run, long_q, long_k, long_v, limit_offsets.cuda(), limit_cols.cuda())
    for cutoff in (128, 256):
        for placement in ('front', 'after-windows', 'interleave'):
            check_reordered_grid(q, k, values, window, 'auto', cutoff, placement)
            check_reordered_grid(long_q, long_k, long_v, limit_plan, 'auto', cutoff, placement)
            check_reordered_grid(long_q, long_k, long_v, long_plan, 'online', cutoff, placement)
            check_reordered_grid(long_q, long_k, long_v, long_plan, 'whole', cutoff, placement)
    light_rows = [torch.arange(length, dtype=torch.int32) for length in (6, 5, 7, 4, 12, 3, 0, 0)]
    heavy_rows = [torch.arange(257, dtype=torch.int32), torch.arange(128, 385, dtype=torch.int32)]
    window_cols = [torch.arange(32, dtype=torch.int32)] * 16 + [torch.arange(32, 64, dtype=torch.int32)] * 16
    grid_rows = window_cols + light_rows + heavy_rows + [torch.empty(0, dtype=torch.int32)] * 6
    grid_offsets = torch.tensor((0, *(row.numel() for row in grid_rows)), dtype=torch.int32).cumsum(0, dtype=torch.int32)
    grid_plan = make_attention_window_plan(grid_offsets, torch.cat(grid_rows), (len(grid_rows), 513)).to("cuda")
    assert grid_plan.starts.numel() == 2 and grid_plan.buckets.max_degree == 257
    assert sum(count for tile, _, count in grid_plan.buckets.bands if tile >= 256) == 2
    assert sum(count for tile, _, count in grid_plan.buckets.bands if tile < 32) >= 6
    grid_q = pitched(len(grid_rows), 33, 48, 2, torch.bfloat16)
    for placement in ('front', 'after-windows', 'interleave'):
        check_reordered_grid(grid_q, long_k, long_v, grid_plan, 'online', 256, placement, short_qk_tile=32)
    # A 32-key window and a 128-key window share the plan with long and empty residual rows.
    wide_window = [torch.arange(row * 8, row * 8 + 8, dtype=torch.int32) for row in range(16)]
    tiled_rows = window_cols[:16] + wide_window + [row[:96] for row in grid_rows[32:]]
    tiled_offsets = torch.tensor((0, *(row.numel() for row in tiled_rows)), dtype=torch.int32)
    tiled_offsets = tiled_offsets.cumsum(0, dtype=torch.int32)
    tiled_cols = torch.cat(tiled_rows)
    tiled_plan = make_attention_window_plan(tiled_offsets, tiled_cols, (len(tiled_rows), 513),
                                             key_tile=128, adaptive_keys=True).to("cuda")
    assert [group[0] for group in tiled_plan.tile_groups] == [32, 128]
    tiled_out = torch.empty((len(tiled_rows), long_v.shape[1]), device=grid_q.device)
    for limit in (32, 64):
        for schedule in ("whole", "online"):
            run = partial(sampled_csr_attention_hybrid, grid_q, long_k, long_v, tiled_plan,
                          single_launch=True, mixed_key_tile_limit=limit, remainder_schedule=schedule,
                          heavy_first_degree=128, heavy_placement="interleave", out=tiled_out)
            assert run() is tiled_out
            check_replay(run, grid_q, long_k, long_v, tiled_offsets.cuda(), tiled_cols.cuda())
    for width, mixed, limit in ((65, True, None), (96, True, 64), (113, False, None)):
        wide_v = pitched(513, width, 144, 3, torch.bfloat16)
        run = partial(sampled_csr_attention_hybrid, grid_q, long_k, wide_v, tiled_plan,
                      single_launch=mixed, mixed_key_tile_limit=limit, remainder_schedule="online",
                      split_window_values=True)
        check_replay(run, grid_q, long_k, wide_v, tiled_offsets.cuda(), tiled_cols.cuda())
        bf16_out = torch.empty((len(tiled_rows), width), device=grid_q.device, dtype=torch.bfloat16)
        assert run(output_dtype=torch.bfloat16, out=bf16_out) is bf16_out
        torch.testing.assert_close(bf16_out, run(split_window_values=False, output_dtype=torch.bfloat16),
                                   atol=0.002, rtol=0.008)
    csr_plan = make_attention_window_plan(grid_offsets, torch.cat(grid_rows), (len(grid_rows), 513),
                                          minimum=1024, key_tile=64).to("cuda")
    assert csr_plan.starts.numel() == 0
    for test_q, plan, schedule in ((grid_q, grid_plan, "online"), (grid_q, csr_plan, "online"),
                                   (long_q, long_plan, "whole")):
        for dtype in (torch.float32, torch.bfloat16):
            run = partial(sampled_csr_attention_hybrid, test_q, long_k, long_v, plan,
                          single_launch=True, remainder_schedule=schedule, output_dtype=dtype)
            out = torch.full((test_q.shape[0], long_v.shape[1]), float("nan"), device=test_q.device, dtype=dtype)
            assert run(out=out) is out
            torch.testing.assert_close(out, run(), atol=0, rtol=0)
            graph, captured = capture(partial(run, out=out))
            assert captured is out
            test_q.neg_()
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, run(), atol=0, rtol=0)
            test_q.neg_()
    alias = grid_q.as_strided((grid_q.shape[0], long_v.shape[1]), (long_v.shape[1], 1))
    invalid_out = torch.empty((long_v.shape[1], grid_q.shape[0]), device=grid_q.device).T
    row_plan = make_row_buckets(offsets_cpu).to("cuda")
    invalid_q = torch.empty((33, 17), device="cuda", dtype=q.dtype).T
    wrong_device = window._replace(buckets=window.buckets._replace(row_ids=window.buckets.row_ids.cpu()))
    calls = [partial(sampled_csr_attention_hybrid, q, k, values, wrong_device, single_launch=True),
             partial(sampled_csr_attention_hybrid, q, k, values, window, remainder_schedule="invalid"),
             partial(sampled_csr_attention_hybrid, q, k, values, window, heavy_first_degree=128),
             partial(sampled_csr_attention_hybrid, q, k, values, window, single_launch=True, heavy_first_degree=64),
             partial(sampled_csr_attention_hybrid, q, k, values, window, single_launch=True,
                     heavy_placement='after-windows'),
             partial(sampled_csr_attention_hybrid, q, k, values, window, single_launch=True,
                     heavy_first_degree=128, heavy_placement='unknown'),
             partial(sampled_csr_attention_hybrid, q, k, values, window, mixed_key_tile_limit=32),
             partial(sampled_csr_attention_hybrid, q, k, values, window, single_launch=True,
                     mixed_key_tile_limit=128),
             partial(sampled_csr_attention_hybrid, q, k, values, window, split_window_values=1),
             partial(sampled_csr_attention_hybrid, grid_q, long_k, long_v, grid_plan, out=invalid_out),
             partial(sampled_csr_attention_hybrid, grid_q, long_k, long_v, grid_plan,
                     out=alias, output_dtype=torch.bfloat16)]
    invalid_v = torch.empty((19, 32), device="cuda", dtype=values.dtype).T
    overlapping_v = values[:1].expand_as(values)
    for bad_q, bad_values in ((invalid_q, values), (q._neg_view(), values), (q, values._neg_view()),
                              (q, invalid_v), (q, overlapping_v)):
        calls.extend((partial(sampled_csr_attention_hybrid, bad_q, k, bad_values, window),
                      partial(sampled_csr_attention, bad_q, k, bad_values, offsets_cpu.cuda(), cols_cpu.cuda(), row_plan)))
    for run in calls:
        try:
            run()
        except ValueError:
            continue
        raise AssertionError("Incompatible attention input was accepted")
    print("56 pitched attention and Graph cases, 27 reordered grid cases, "
          "4 mixed key tile limit cases, 3 split window value cases, "
          "6 output-buffer cases and 21 invalid input checks passed")


if __name__ == "__main__":
    main()
