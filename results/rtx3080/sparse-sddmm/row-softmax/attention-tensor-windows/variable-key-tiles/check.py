import torch
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan, sampled_csr_attention_hybrid
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench import expected_probabilities

torch.manual_seed(712)
with torch.inference_mode():
    neighbors = []
    for size in (128, 32, 64):
        neighbors.extend([[], [size - 2, size - 1]] + [list(range(size))] * 14)
    neighbors.extend([[0, 31, 32, 63, 64, 95, 96, 127], []])
    lengths = torch.tensor([len(row) for row in neighbors], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32)))
    cols = torch.tensor([key for row in neighbors for key in row], dtype=torch.int32)
    opts = dict(key_tile=128, adaptive_keys=True)
    plan = make_attention_window_plan(offsets, cols, (len(neighbors), 128), **opts).to("cuda")
    assert tuple(group[:2] for group in plan.tile_groups) == ((32, 1), (64, 1), (128, 1))
    assert plan.starts.tolist() == [16, 32, 0]
    q = torch.randn((len(neighbors), 33), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((128, 33), dtype=torch.bfloat16, device="cuda")
    v = torch.randn((128, 19), dtype=torch.bfloat16, device="cuda")
    degree, ids = lengths.cuda(), cols.cuda()
    rows = torch.arange(len(neighbors), device="cuda").repeat_interleave(degree)
    for single, warps in ((False, 2), (True, 2), (True, 4)):
        def run():
            return sampled_csr_attention_hybrid(q, k, v, plan, single_launch=single, remainder_warps=warps)
        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        v.add_(0.125)
        out.fill_(float("nan"))
        graph.replay()
        weights = expected_probabilities(q, k, rows, ids, degree)
        expected = torch.segment_reduce(weights.double()[:, None] * v[ids].double(), "sum", lengths=degree).float()
        torch.testing.assert_close(out, expected, atol=4e-5, rtol=2e-5)
        assert (out[degree == 0] == 0).all()
    print("All three adaptive key groups, mask words, empty rows and SIMT tail passed Graph replay")
