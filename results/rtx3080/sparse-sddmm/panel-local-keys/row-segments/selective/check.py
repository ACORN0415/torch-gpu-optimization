import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def match_plan(plan, baseline):
    count = len(baseline.tail_cols)
    if plan.tail_row_bases is None:
        rows = plan.tail_rows.int()
    else:
        rows = plan.tail_rows.int() + plan.tail_row_bases.repeat_interleave(8)[:len(plan.tail_rows)]
    if plan.tail_flat_edges is None:
        short = torch.arange(len(rows), dtype=torch.int64)
    else:
        short = plan.tail_flat_edges.long()
    tail_rows = torch.full((count,), -1, dtype=torch.int32)
    writes = torch.zeros(count, dtype=torch.int32)
    tail_rows[short] = rows
    writes[short] += 1
    segments = plan.tail_segments
    if segments is not None:
        if plan.tail_flat_edges is None:
            assert segments[-1].tolist() == [-1, count]
            runs = zip(segments[:-1, 0], segments[:-1, 1], segments[1:, 1])
        else:
            runs = segments
        for row, start, stop in runs:
            assert 0 <= start < stop <= count and stop - start <= 16
            tail_rows[start:stop] = row
            writes[start:stop] += 1
    assert torch.all(writes == 1)
    if len(baseline.destinations):
        order = plan.destinations.argsort()
        baseline_order = baseline.destinations.argsort()
        torch.testing.assert_close(plan.destinations[order], baseline.destinations[baseline_order])
    else:
        assert not len(plan.destinations)
        order = baseline_order = slice(None)
    torch.testing.assert_close(tail_rows[order], baseline.tail_rows[baseline_order])
    torch.testing.assert_close(plan.tail_cols.int()[order], baseline.tail_cols[baseline_order])


@torch.inference_mode()
def main():
    torch.manual_seed(41)
    m, n = 37, 353
    degree = (0, 1, 2, 7, 8, 9, 16, 31, 32, 33, 70)
    rows_list = []
    for row in range(m):
        noisy = torch.randperm(n - 32)[:degree[row % len(degree)]].sort().values + 32
        shared = torch.arange(15) if row < 16 else torch.empty(0, dtype=torch.int64)
        rows_list.append(torch.cat((shared, noisy)).int())
    counts = torch.tensor(list(map(len, rows_list)), dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    cols = torch.cat(rows_list)
    rows_gpu, cols_gpu = torch.arange(m).repeat_interleave(counts).cuda(), cols.cuda()
    checks = 0
    for minimum in (64, 256):
        for order in ("tile", "csr"):
            opts = dict(minimum=minimum, tail_order=order, panel_columns=True)
            baseline = make_hybrid_plan(offsets, cols, (m, n), **opts)
            assert bool(len(baseline.blocks)) == (minimum == 64)
            for threshold in (0, 4, 8, 16, 32):
                for compact in (False, True):
                    plan = make_hybrid_plan(offsets, cols, (m, n), **opts, compact_tail=compact,
                                            tail_row_segment_size=16, tail_row_min_run=threshold)
                    match_plan(plan, baseline)
                    if order == "csr" and threshold == 16:
                        assert len(plan.tail_rows) and plan.tail_segments is not None
                        assert (plan.tail_flat_edges is not None) == (minimum == 256)
                    plan = plan.to("cuda")
                    for dtype in (torch.float16, torch.bfloat16):
                        a, b = (torch.empty((size, pitch), device="cuda", dtype=dtype)[:, :73].normal_()
                                for size, pitch in ((m, 96), (n, 112)))
                        expected = reference(a, b, rows_gpu, cols_gpu)
                        for edges, warps in ((4, 1), (32, 4)):
                            for fused in (False, True):
                                def run():
                                    return sampled_dot_hybrid(a, b, plan, tail_split_features=True, tail_fuse_queues=fused,
                                                              tail_edges_per_program=edges, tail_num_warps=warps)
                                torch.testing.assert_close(run(), expected, atol=3e-5, rtol=2e-5)
                                checks += 1
                        if order == "csr" and threshold == 16 and compact:
                            graph, out = capture(run)
                            a.neg_()
                            out.fill_(float("nan"))
                            graph.replay()
                            torch.testing.assert_close(out, -expected, atol=3e-5, rtol=2e-5)
    short_ptr = torch.arange(9, dtype=torch.int32)
    short_cols = torch.arange(8, dtype=torch.int32)
    short = make_hybrid_plan(short_ptr, short_cols, (8, 8), minimum=256,
                             tail_row_segment_size=16, tail_row_min_run=4)
    assert short.tail_segments is None and len(short.tail_rows) == len(short_cols)
    long = make_hybrid_plan(torch.tensor([0, 64], dtype=torch.int32),
                            torch.arange(64, dtype=torch.int32), (1, 64), minimum=256,
                            tail_row_segment_size=16, tail_row_min_run=4)
    assert long.tail_segments.shape == (5, 2) and not len(long.tail_rows)
    print(f"{checks} FP16/BF16 GPU checks passed. Split/fused queues, both layouts and edge orders passed.")
    print("Changed-input CUDA Graph replay passed for the fused queues.")
    print("CPU reconstruction confirmed exactly-once CSR writes and both homogeneous queue fallbacks.")


if __name__ == "__main__":
    main()
