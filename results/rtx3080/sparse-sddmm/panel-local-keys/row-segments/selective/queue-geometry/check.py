import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    torch.manual_seed(53)
    m, n = 37, 353
    degrees = (1, 3, 8, 11, 20, 33, 64)
    cols_by_row = []
    for row in range(m):
        tail = torch.randperm(n - 32)[:degrees[row % len(degrees)]].sort().values + 32
        dense = torch.arange(15) if row < 16 else torch.empty(0, dtype=torch.int64)
        cols_by_row.append(torch.cat((dense, tail)).int())
    counts = torch.tensor([len(col) for col in cols_by_row], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    cols = torch.cat(cols_by_row)
    rows_gpu, cols_gpu = torch.arange(m).repeat_interleave(counts).cuda(), cols.cuda()
    mixed = {
        minimum: make_hybrid_plan(offsets, cols, (m, n), minimum=minimum, tail_order="csr",
                                  panel_columns=True, compact_tail=True, tail_row_segment_size=16,
                                  tail_row_min_run=8).to("cuda")
        for minimum in (64, 256)
    }
    for minimum, plan in mixed.items():
        assert plan.tail_segments is not None and plan.tail_rows.numel()
        assert (plan.tail_flat_edges is not None) == (minimum == 256)

    cases = (
        (4, 1, 8, 1, True),
        (16, 2, 8, 2, True),
        (8, 1, 4, 1, True),
        (4, 1, 8, 2, False),
        (32, 4, 16, 2, False),
        (8, 2, 4, 1, False),
    )
    checks = 0
    for k in (17, 128, 257, 513):
        for dtype in (torch.float16, torch.bfloat16):
            a, b = (torch.full((size, k + pad), float("nan"), device="cuda", dtype=dtype)[:, :k]
                    for size, pad in ((m, 7), (n, 15)))
            a.normal_()
            b.normal_()
            expected = reference(a, b, rows_gpu, cols_gpu)
            atol = 6e-5 if k > 512 else 3e-5
            for plan in mixed.values():
                for flat_e, flat_w, seg_e, seg_w, fuse in cases:
                    launch = dict(tail_edges_per_program=flat_e, tail_num_warps=flat_w,
                                  tail_segment_edges_per_program=seg_e, tail_segment_num_warps=seg_w,
                                  tail_fuse_queues=fuse, tail_split_features=True)

                    def run():
                        return sampled_dot_hybrid(a, b, plan, **launch)

                    actual = run()
                    torch.testing.assert_close(actual, expected, atol=atol, rtol=2e-5)
                    if fuse:
                        separate = sampled_dot_hybrid(a, b, plan, **(launch | {"tail_fuse_queues": False}))
                        torch.testing.assert_close(actual, separate, atol=0, rtol=0)
                        if k in (17, 257) and flat_e == 4:
                            graph, out = capture(run)
                            a.neg_()
                            out.fill_(float("nan"))
                            graph.replay()
                            torch.testing.assert_close(out, -expected, atol=atol, rtol=2e-5)
                            a.neg_()
                    checks += 1
    baseline = sampled_dot_hybrid(a, b, mixed[64], tail_fuse_queues=True)
    explicit = sampled_dot_hybrid(a, b, mixed[64], tail_fuse_queues=True,
                                  tail_segment_edges_per_program=8, tail_segment_num_warps=4)
    torch.testing.assert_close(baseline, explicit, atol=0, rtol=0)
    for single in (
        make_hybrid_plan(offsets, cols, (m, n), minimum=256).to("cuda"),
        make_hybrid_plan(offsets, cols, (m, n), minimum=256, tail_row_segment_size=32).to("cuda"),
    ):
        actual = sampled_dot_hybrid(a, b, single, tail_num_warps=2, tail_segment_num_warps=1,
                                    tail_segment_edges_per_program=4, tail_fuse_queues=True)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=2e-5)
    for invalid in (
        dict(tail_segment_edges_per_program=6),
        dict(tail_segment_num_warps=True),
        dict(tail_num_warps=2, tail_segment_num_warps=1, tail_fuse_queues=True),
    ):
        try:
            sampled_dot_hybrid(a, b, mixed[64], **invalid)
        except ValueError:
            continue
        raise AssertionError("accepted incompatible queue launch settings")
    print(f"{checks} FP16/BF16 GPU checks passed with heterogeneous edge geometry and NaN pitch padding.")
    print("Fused/separate parity, changed-input graph replay, inherited settings and one-queue fallbacks passed.")


if __name__ == "__main__":
    main()
