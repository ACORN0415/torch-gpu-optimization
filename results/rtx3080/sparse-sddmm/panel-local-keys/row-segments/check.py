import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    torch.manual_seed(31)
    m, n = 37, 353
    rng = torch.Generator().manual_seed(19)
    degree = (0, 1, 7, 8, 9, 17, 33, 65)
    rows_list = []
    for row in range(m):
        noisy = torch.randperm(n - 32, generator=rng)[:degree[row % len(degree)]] + 32
        shared = torch.arange(15) if row < 16 else torch.empty(0, dtype=torch.int64)
        rows_list.append(torch.cat((shared, noisy.sort().values)).int())
    counts = torch.tensor([len(row) for row in rows_list], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    cols = torch.cat(rows_list)
    original_rows = torch.arange(m).repeat_interleave(counts)
    rows_gpu, cols_gpu = original_rows.cuda(), cols.cuda()
    permutation = torch.arange(m - 1, -1, -1, dtype=torch.int32)
    checks = 0
    for minimum in (64, 256):
        for order in ("tile", "csr"):
            opts = dict(minimum=minimum, panel_columns=True, tail_order=order, row_order=permutation)
            baseline = make_hybrid_plan(offsets, cols, (m, n), **opts)
            assert bool(len(baseline.blocks)) == (minimum == 64)
            for cap in (8, 16, 32):
                for compact in (False, True):
                    plan_cpu = make_hybrid_plan(offsets, cols, (m, n), **opts,
                                                tail_row_segment_size=cap, compact_tail=compact)
                    row, begin = plan_cpu.tail_segments.T
                    lengths = begin.diff()
                    assert begin[0] == 0 and begin[-1] == len(baseline.tail_rows)
                    assert row[-1] == -1 and (0 < lengths).all() and (lengths <= cap).all()
                    assert not len(plan_cpu.tail_rows) and plan_cpu.tail_row_bases is None
                    torch.testing.assert_close(row[:-1].repeat_interleave(lengths), baseline.tail_rows)
                    torch.testing.assert_close(plan_cpu.tail_cols.int(), baseline.tail_cols)
                    torch.testing.assert_close(plan_cpu.destinations, baseline.destinations)
                    plan = plan_cpu.to("cuda")
                    for dtype in (torch.float16, torch.bfloat16):
                        a, b = (torch.full((size, pitch), float("nan"), device="cuda", dtype=dtype)[:, :73]
                                for size, pitch in ((m, 96), (n, 112)))
                        a.normal_()
                        b.normal_()
                        expected = reference(a, b, rows_gpu, cols_gpu)
                        for edges, warps in ((4, 1), (8, 2), (32, 4)):
                            def run():
                                return sampled_dot_hybrid(a, b, plan, tail_edges_per_program=edges,
                                                          tail_num_warps=warps, tail_split_features=True)
                            torch.testing.assert_close(run(), expected, atol=3e-5, rtol=2e-5)
                            checks += 1
                        if cap == 8 and compact:
                            graph, output = capture(run)
                            a.neg_()
                            output.fill_(float("nan"))
                            graph.replay()
                            torch.testing.assert_close(output, -expected, atol=3e-5, rtol=2e-5)

    empty = make_hybrid_plan(torch.zeros_like(offsets), cols[:0], (m, n), tail_row_segment_size=32).to("cuda")
    assert empty.tail_segments is None and not sampled_dot_hybrid(a, b, empty).numel()
    for invalid in (True, -1, 7, 64, 8.0):
        try:
            make_hybrid_plan(offsets, cols, (m, n), tail_row_segment_size=invalid)
        except ValueError:
            continue
        raise AssertionError("accepted an unsupported row segment size")
    print(f"{checks} FP16/BF16 GPU comparisons passed with poisoned pitch padding, both edge orders and mixed/all-SIMT plans.")
    print("CPU segment reconstruction, short final segments, changed-input graph replay, empty plans and validation passed.")


if __name__ == "__main__":
    main()
