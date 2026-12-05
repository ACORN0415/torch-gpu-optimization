import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import make_hybrid_plan, sampled_dot_hybrid
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench import TAIL_GEOMETRIES
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import reference
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    torch.manual_seed(19)
    comparisons = 0
    for tail_count in (1, 5, 9, 17, 31, 33):
        for minimum in (64, 256):
            dense = minimum == 64
            m, n = 24, 320
            rows = [[] for _ in range(m)]
            if dense:
                rows[:16] = [list(range(16))] * 16
            for edge in range(tail_count):
                rows[16 + edge % 8].append(255 + edge)
            counts = torch.tensor([len(cols) for cols in rows], dtype=torch.int32)
            offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
            cols = torch.tensor([col for row in rows for col in row], dtype=torch.int32)
            rows_cuda = torch.arange(m).repeat_interleave(counts).cuda()
            cols_cuda = cols.cuda()
            for order in ("tile", "csr"):
                raw = make_hybrid_plan(offsets, cols, (m, n), minimum=minimum,
                                       tail_order=order, panel_columns=True)
                packed = make_hybrid_plan(offsets, cols, (m, n), minimum=minimum,
                                          tail_order=order, panel_columns=True, compact_tail=True)
                assert len(packed.tail_rows) == tail_count and len(packed.blocks) == int(dense)
                raw, packed = raw.to("cuda"), packed.to("cuda")
                for dtype in (torch.float16, torch.bfloat16):
                    a, b = (torch.randn((size, 73), device="cuda", dtype=dtype) for size in (m, n))
                    expected = reference(a, b, rows_cuda, cols_cuda)
                    for plan in (raw, packed):
                        for edges, warps in TAIL_GEOMETRIES:
                            def run():
                                return sampled_dot_hybrid(a, b, plan, tail_edges_per_program=edges,
                                                          tail_num_warps=warps)
                            torch.testing.assert_close(run(), expected, atol=3e-5, rtol=2e-5)
                            if (edges, warps) in ((4, 1), (32, 4)):
                                graph, out = capture(run)
                                a.neg_()
                                out.fill_(float("nan"))
                                graph.replay()
                                torch.testing.assert_close(out, -expected, atol=3e-5, rtol=2e-5)
                                a.neg_()
                            comparisons += 1
    for bad in (dict(tail_edges_per_program=0), dict(tail_edges_per_program=True),
                dict(tail_num_warps=3), dict(tail_num_warps=2.0)):
        try:
            sampled_dot_hybrid(a, b, packed, **bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid tail launch settings {bad}")
    print(f"{comparisons} FP16/BF16 checks passed for partial tails, raw/compact plans and both row orders.")
    print("Four- and 32-edge launches passed changed-input graph replay. Invalid settings rejected.")


if __name__ == "__main__":
    main()
