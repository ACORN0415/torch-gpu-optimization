import torch
import triton

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_column_groups, make_hybrid_plan, make_row_pairs, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


def pitched(tensor, alignment, offset=0):
    n, k = tensor.shape
    pitch = triton.cdiv(k + offset, alignment) * alignment + alignment
    storage = torch.full((n, pitch), float("nan"), dtype=tensor.dtype, device=tensor.device)
    view = storage[:, offset:offset + k]
    return view.copy_(tensor)


@torch.inference_mode()
def main():
    torch.manual_seed(25)
    m, n = 69, 95
    row_lists = [list(range(64)) if row < 64 else [row, n - 1] for row in range(m)]
    counts = torch.tensor(list(map(len, row_lists)), dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    cols = torch.tensor([col for row in row_lists for col in row], dtype=torch.int32)
    rows_gpu = torch.arange(m).repeat_interleave(counts).cuda()
    cols_gpu = cols.cuda()
    ordered = make_hybrid_plan(offsets, cols, (m, n), minimum=64, compact_tail=True)
    panels = make_hybrid_plan(offsets, cols, (m, n), minimum=64, compact_tail=True,
                              compact_mapping=True, panel_columns=True)
    permuted = make_hybrid_plan(offsets, cols, (m, n), minimum=256, compact_tail=True,
                                row_order=torch.arange(m - 1, -1, -1).int())
    diagonal_offsets = torch.arange(9, dtype=torch.int32)
    all_tail = make_hybrid_plan(diagonal_offsets, torch.arange(8, dtype=torch.int32), (8, 8),
                                minimum=64, compact_tail=True).to("cuda")
    cuda_ordered, cuda_panels, cuda_permuted = (p.to("cuda") for p in (ordered, panels, permuted))
    assert len(ordered.blocks) and len(panels.blocks) and len(ordered.tail_rows)
    assert not len(all_tail.blocks)
    row_pairs = make_row_pairs(ordered, max_tiles=4)
    key_groups = make_column_groups(ordered, max_tiles=4)
    assert (row_pairs[:, 3] >= 0).any() and (key_groups.tile_ids[:, 3] >= 0).any()
    choices = (
        (cuda_ordered, {}),
        (cuda_ordered, dict(pairs=row_pairs.cuda())),
        (cuda_ordered, dict(key_groups=key_groups.to("cuda"))),
        (cuda_ordered, dict(key_groups=key_groups.to("cuda"), key_row_major=True)),
        (cuda_panels, {}),
        (cuda_permuted, {}),
    )
    checks = 0
    for k in (17, 32, 65, 257, 513):
        for dtype in (torch.float16, torch.bfloat16):
            a, b = (torch.randn((size, k), device="cuda", dtype=dtype) for size in (m, n))
            ap, bp = pitched(a, 16), pitched(b, 32)
            offset_a = pitched(a, 16, offset=1)
            expected = reference(a, b, rows_gpu, cols_gpu)
            for plan, opts in choices:
                for x, y in ((a, bp), (ap, b), (ap, bp), (offset_a, bp)):
                    result = sampled_dot_hybrid(x, y, plan, tail_split_features=True, **opts)
                    torch.testing.assert_close(result, expected, atol=6e-5, rtol=2e-5)
                    checks += 1
            small_a, small_b = ap[:8], bp[:8]
            expected_tail = (small_a.double() * small_b.double()).sum(dim=1).float()
            actual_tail = sampled_dot_hybrid(small_a, small_b, all_tail, tail_split_features=True)
            torch.testing.assert_close(actual_tail, expected_tail, atol=3e-5, rtol=2e-5)
            if k == 257:
                def run():
                    return sampled_dot_hybrid(ap, bp, cuda_panels, tail_split_features=True)
                graph, out = capture(run)
                ap.neg_()
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(out, -expected, atol=6e-5, rtol=2e-5)
    for invalid in (
        a.as_strided(a.shape, (1, 1)),
        torch.empty((m, k * 2), device=a.device, dtype=a.dtype)[:, ::2],
    ):
        try:
            sampled_dot_hybrid(invalid, b, cuda_ordered)
        except ValueError:
            continue
        raise AssertionError("accepted overlapping rows or a nonunit feature stride")
    print(f"{checks} FP16/BF16 checks passed with unequal pitches, aligned/misaligned views and poisoned padding.")
    print("Mixed, row-grouped, key-grouped, permuted and all-SIMT schedules, changed-input replay, and layout validation passed.")


if __name__ == "__main__":
    main()
