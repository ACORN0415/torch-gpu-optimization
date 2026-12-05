"""Check one-grid SDDMM with separate and fixed-buffer controls."""

from itertools import product

import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import (
    bind_sampled_dot_hybrid, make_column_groups, make_hybrid_plan, make_row_pairs, sampled_dot_hybrid,
)


def fixture():
    m, n = 37, 353
    generator = torch.Generator().manual_seed(53)
    degrees = (1, 3, 8, 11, 20, 33, 64)
    parts = []
    for row in range(m):
        tail = torch.randperm(n - 32, generator=generator)[:degrees[row % len(degrees)]].sort().values + 32
        parts.append(torch.cat((torch.arange(15 if row < 16 else 0), tail)).int())
    counts = torch.tensor([v.numel() for v in parts], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    return offsets, torch.cat(parts), torch.arange(m).repeat_interleave(counts), (m, n)


def check(dtype, width, case):
    offsets, columns, rows, shape = fixture()
    plan = make_hybrid_plan(offsets, columns, shape, minimum=64, tail_order="csr",
                            panel_columns=case == "panel", compact_tail=True,
                            tail_row_segment_size=16, tail_row_min_run=8)
    assert plan.blocks.numel() and plan.tail_rows.numel() and plan.tail_segments is not None
    settings = dict(tail_split_features=True, tail_fuse_queues=True)
    if case == "row":
        settings["pairs"] = make_row_pairs(plan).cuda()
    elif case == "key":
        settings["key_groups"] = make_column_groups(plan).to("cuda")
        settings["key_row_major"] = True
    plan = plan.to("cuda")
    features = [(((torch.arange(rows * width) % scale) - 5) / 16).reshape(rows, width).to(dtype)
                for rows, scale in zip(shape, (11, 13))]
    inputs = [torch.full((rows, width + 7), float("nan"), device="cuda", dtype=dtype)[:, 1:width + 1].copy_(src.cuda())
              for rows, src in zip(shape, features)]
    a, b = inputs
    ref = (features[0][rows].double() * features[1][columns.long()].double()).sum(1).float()
    old = sampled_dot_hybrid(a, b, plan, **settings)
    new = sampled_dot_hybrid(a, b, plan, fuse_tile_tail=True, **settings)
    torch.testing.assert_close(old, new, atol=0, rtol=0)
    torch.testing.assert_close(new.cpu(), ref, atol=0, rtol=0)
    storage = torch.full((columns.numel() + 2,), 91, dtype=torch.float32, device="cuda")
    out = storage[1:-1]
    bound = bind_sampled_dot_hybrid(a, b, plan, out=out, fuse_tile_tail=True, **settings)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        out.fill_(float("nan"))
        assert bound() is out
        before = out.clone()
        with torch.cuda.graph(graph, stream=stream):
            assert bound() is out
        b.neg_()
        out.fill_(float("nan"))
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    torch.testing.assert_close(before.cpu(), ref, atol=0, rtol=0)
    torch.testing.assert_close(out.cpu(), -ref, atol=0, rtol=0)
    assert storage[0].item() == storage[-1].item() == 91


if __name__ == "__main__":
    torch.set_num_threads(2)
    for options in product((torch.float16, torch.bfloat16), (17, 73, 257), ("ordinary", "row", "key", "panel")):
        check(*options)
    print("24 one-grid SDDMM cases passed exact FP64, output guards and bound replay on a side stream")
