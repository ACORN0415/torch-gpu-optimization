import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_column_groups, make_hybrid_plan, make_row_pairs, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    torch.manual_seed(18)
    m, n = 37, 97
    offsets, lists = [0], []
    for row in range(m):
        if row < 16:
            cols = sorted({*range(0, 64, 4), row * 3 + 1})
        elif row < 32:
            cols = sorted({*range(1, 96, 3), row % 16})
        else:
            cols = sorted({row, 60, 84, (row - 30) * 2})
        lists.extend(cols)
        offsets.append(len(lists))
    offsets, cols = (torch.tensor(v, dtype=torch.int32) for v in (offsets, lists))
    original_rows = torch.arange(m).repeat_interleave(offsets.diff()).cuda()
    original_cols = cols.cuda()
    row_order = torch.cat((torch.arange(15, -1, -1), torch.arange(31, 15, -1), torch.arange(32, 37))).int()
    for dtype in (torch.float16, torch.bfloat16):
        a, b = (torch.randn((size, 73), device="cuda", dtype=dtype) for size in (m, n))
        for compact in (False, True):
            base = make_hybrid_plan(offsets, cols, (m, n), row_order=row_order, minimum=20,
                                    panel_columns=True, compact_mapping=compact, bucket_tiles=True)
            assert base.tile_columns.shape == (len(base.blocks), 16)
            assert (base.tile_columns == n).any() and base.tail_cols.numel()
            try:
                make_column_groups(base)
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted a global key schedule for panel columns.")
            plan = base.to("cuda")
            for pairs in (None, make_row_pairs(base).cuda(), make_row_pairs(base, max_tiles=4).cuda()):
                def run():
                    return sampled_dot_hybrid(a, b, plan, pairs=pairs)
                expected = reference(a, b, original_rows, original_cols)
                torch.testing.assert_close(run(), expected, atol=3e-5, rtol=2e-5)
                graph, out = capture(run)
                a.neg_()
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(out, -expected, atol=3e-5, rtol=2e-5)
        legacy_cpu = make_hybrid_plan(offsets, cols, (m, n), minimum=20)
        legacy = legacy_cpu.to("cuda")
        expected = reference(a, b, original_rows, original_cols)
        torch.testing.assert_close(sampled_dot_hybrid(a, b, legacy), expected, atol=3e-5, rtol=2e-5)
        for width in (2, 4):
            key_groups = make_column_groups(legacy_cpu, max_tiles=width).to("cuda")
            for row_major in (False, True):
                actual = sampled_dot_hybrid(a, b, legacy, key_groups=key_groups, key_row_major=row_major)
                torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)
        empty = make_hybrid_plan(torch.zeros(m + 1, dtype=torch.int32), cols[:0], (m, n),
                                 panel_columns=True).to("cuda")
        assert sampled_dot_hybrid(a, b, empty).numel() == 0
        print(dtype, "panel partial tiles, CSR ordering, compact mapping, row groups, legacy key groups and graph updates passed")


main()
