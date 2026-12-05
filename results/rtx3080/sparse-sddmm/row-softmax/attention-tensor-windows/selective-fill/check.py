import torch
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan, sampled_csr_attention_hybrid
from torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench import expected_probabilities

torch.manual_seed(812)
with torch.inference_mode():
    cases = {
        "all empty": [[] for _ in range(17)],
        "uncovered empty tail": [list(range(32)) for _ in range(16)] + [[]],
        "oversized remainder": [list(range(32)) for _ in range(16)] + [list(range(700)), []],
    }
    for name, neighbors in cases.items():
        lengths = torch.tensor([len(cols) for cols in neighbors], dtype=torch.int32)
        offsets = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32)))
        columns = torch.tensor([c for cols in neighbors for c in cols], dtype=torch.int32)
        plan = make_attention_window_plan(offsets, columns, (len(neighbors), 700)).to("cuda")
        q = torch.randn((len(neighbors), 64), dtype=torch.bfloat16, device="cuda")
        k = torch.randn((700, 64), dtype=torch.bfloat16, device="cuda")
        v = torch.randn((700, 67), dtype=torch.bfloat16, device="cuda")
        selective = sampled_csr_attention_hybrid(q, k, v, plan)
        full = sampled_csr_attention_hybrid(q, k, v, plan, fuse_remainder_fill=False)
        degrees = lengths.cuda()
        ids = columns.cuda()
        rows = torch.arange(len(neighbors), device="cuda").repeat_interleave(degrees)
        prob = expected_probabilities(q, k, rows, ids, degrees)
        if ids.numel():
            expected = torch.segment_reduce(prob.double()[:, None] * v[ids].double(), "sum", lengths=degrees).float()
        else:
            expected = torch.zeros_like(selective)
        torch.testing.assert_close(selective, full, atol=1e-6, rtol=2e-5)
        torch.testing.assert_close(selective, expected, atol=4e-5, rtol=2e-5)
        assert (selective[degrees == 0] == 0).all()
        print(f"{name}: selective fill and FP64 reference matched")
