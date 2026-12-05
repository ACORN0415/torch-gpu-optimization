import torch
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan, sampled_csr_attention_hybrid
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench import expected_probabilities

torch.manual_seed(1318)
with torch.inference_mode():
    n = 32769
    for high in (32767, 32768):
        keys = list(range(high - 31, high + 1))
        neighbors = [[], keys[1:]] + [keys] * 14 + [[0, n - 1], []]
        degree_cpu = torch.tensor([len(row) for row in neighbors], dtype=torch.int32)
        offsets = torch.cat((torch.zeros(1, dtype=torch.int32), degree_cpu.cumsum(0, dtype=torch.int32)))
        cols = torch.tensor([key for row in neighbors for key in row], dtype=torch.int32)
        wide = make_attention_window_plan(offsets, cols, (len(neighbors), n), key_tile=64)
        compact = make_attention_window_plan(offsets, cols, (len(neighbors), n), key_tile=64, compact_keys=True)
        assert compact.starts.numel() == 1
        assert compact.columns.dtype == (torch.int16 if high == 32767 else torch.int32)
        assert compact.remaining.dtype == torch.int32
        torch.testing.assert_close(compact.columns.int(), wide.columns, atol=0, rtol=0)
        q = torch.randn((len(neighbors), 33), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((n, 33), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((n, 19), dtype=torch.bfloat16, device="cuda")
        wide, compact = wide.to("cuda"), compact.to("cuda")
        degree, ids = degree_cpu.cuda(), cols.cuda()
        rows = torch.arange(len(neighbors), device="cuda").repeat_interleave(degree)
        for single_launch in (False, True):
            def run(plan):
                return sampled_csr_attention_hybrid(q, k, v, plan, single_launch=single_launch, remainder_warps=4)
            run(compact)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = run(compact)
            v.add_(0.125)
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, run(wide), atol=4e-6, rtol=2e-5)
            weights = expected_probabilities(q, k, rows, ids, degree)
            expected = torch.segment_reduce(weights.double()[:, None] * v[ids].double(), "sum", lengths=degree).float()
            torch.testing.assert_close(out, expected, atol=4e-5, rtol=2e-5)
        print(f"largest covered key {high}: {compact.columns.dtype}, mixed Graph replay passed", flush=True)
