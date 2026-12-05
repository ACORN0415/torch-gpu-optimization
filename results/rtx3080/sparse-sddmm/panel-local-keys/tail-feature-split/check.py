import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    torch.manual_seed(21)
    m, n = 33, 65
    rows = [list(range(15)) if row < 16 else [row % 16, 32 + row % 16] for row in range(m)]
    counts = torch.tensor(list(map(len, rows)), dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    cols = torch.tensor([col for row in rows for col in row], dtype=torch.int32)
    rows_cuda, cols_cuda = torch.arange(m).repeat_interleave(counts).cuda(), cols.cuda()
    plans = [make_hybrid_plan(offsets, cols, (m, n), minimum=minimum, compact_tail=compact,
                              panel_columns=True, tail_order=order).to("cuda")
             for minimum, order in ((64, "tile"), (256, "csr")) for compact in (False, True)]
    assert len(plans[0].blocks) and not len(plans[2].blocks)
    comparisons = 0
    for k in (1, 65, 127, 128, 129, 256, 257, 383, 511, 513, 1023, 1024):
        for dtype in (torch.float16, torch.bfloat16):
            a, b = (torch.randn((size, k), device="cuda", dtype=dtype) for size in (m, n))
            expected = reference(a, b, rows_cuda, cols_cuda)
            for plan in plans:
                for edges, warps in ((4, 1), (8, 4), (32, 4)):
                    launch = dict(tail_edges_per_program=edges, tail_num_warps=warps)

                    def run():
                        return sampled_dot_hybrid(a, b, plan, tail_split_features=True, **launch)

                    actual = run()
                    torch.testing.assert_close(actual, expected, atol=6e-5, rtol=2e-5)
                    if k & (k - 1) == 0:
                        baseline = sampled_dot_hybrid(a, b, plan, **launch)
                        torch.testing.assert_close(actual, baseline, atol=0, rtol=0)
                    if k in (65, 257, 513) and edges == 32:
                        graph, out = capture(run)
                        a_before, b_before = a.clone(), b.clone()
                        a.zero_()
                        b.zero_()
                        a[:, -1].fill_(2)
                        b[:, -1].fill_(3)
                        out.fill_(float("nan"))
                        graph.replay()
                        torch.testing.assert_close(out, torch.full_like(out, 6), atol=0, rtol=0)
                        a.copy_(a_before)
                        b.copy_(b_before)
                    comparisons += 1
    try:
        sampled_dot_hybrid(a, b, plans[0], tail_split_features=1)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted a non-boolean tail_split_features value")
    print(f"{comparisons} FP16/BF16 comparisons passed, with CSR and tile order, raw and compact plans.")
    print("Power-of-two paths were identical. Suffix-only graph replays and option validation passed.")


if __name__ == "__main__":
    main()
