import torch
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan, sampled_csr_attention_hybrid
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench import expected_probabilities

torch.manual_seed(1207)
with torch.inference_mode():
    for key_tile in (32, 64, 128):
        full = list(range(key_tile))
        neighbors = [[], list(range(key_tile - 2, key_tile))] + [full] * 14 + [[0, key_tile - 1], []]
        degrees_cpu = torch.tensor([len(row) for row in neighbors], dtype=torch.int32)
        offsets = torch.cat((torch.zeros(1, dtype=torch.int32), degrees_cpu.cumsum(0, dtype=torch.int32)))
        cols = torch.tensor([key for row in neighbors for key in row], dtype=torch.int32)
        plan = make_attention_window_plan(offsets, cols, (len(neighbors), key_tile), key_tile=key_tile).to("cuda")
        assert plan.starts.numel() == 1
        q = torch.randn((len(neighbors), 33), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((key_tile, 33), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((key_tile, 19), dtype=torch.bfloat16, device="cuda")
        degrees, ids = degrees_cpu.cuda(), cols.cuda()
        rows = torch.arange(len(neighbors), device="cuda").repeat_interleave(degrees)

        for single_launch, warps in ((False, 2), (True, 2), (True, 4)):
            def run():
                return sampled_csr_attention_hybrid(q, k, v, plan, single_launch=single_launch,
                                                   remainder_warps=warps)

            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = run()
            v.add_(0.125)
            out.fill_(float("nan"))
            graph.replay()
            weights = expected_probabilities(q, k, rows, ids, degrees)
            expected = torch.segment_reduce(weights.double()[:, None] * v[ids].double(),
                                            "sum", lengths=degrees).float()
            torch.testing.assert_close(out, expected, atol=4e-5, rtol=2e-5)
            assert (out[degrees == 0] == 0).all()
        print(f"{key_tile} keys: all mask words, empty rows, odd widths and mixed Graph replay passed", flush=True)
