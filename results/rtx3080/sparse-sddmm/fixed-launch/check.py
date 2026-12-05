"""Verify fixed-output SDDMM against FP64 and exercise capture on a side stream."""

import itertools

import torch

from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import (
    bind_sampled_dot_hybrid,
    make_column_groups,
    make_hybrid_plan,
    make_row_pairs,
    sampled_dot_hybrid,
)


def fixture():
    generator = torch.Generator().manual_seed(53)
    m, n = 37, 353
    degrees = (1, 3, 8, 11, 20, 33, 64)
    buckets = []
    for row in range(m):
        tail = torch.randperm(n - 32, generator=generator)[:degrees[row % len(degrees)]].sort().values + 32
        regular = torch.arange(15) if row < 16 else torch.empty(0, dtype=torch.int64)
        buckets.append(torch.cat((regular, tail)).int())
    counts = torch.tensor([x.numel() for x in buckets], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), counts.cumsum(0, dtype=torch.int32)))
    return offsets, torch.cat(buckets), torch.arange(m).repeat_interleave(counts), (m, n)


def pitched(n, k, pad, dtype):
    logical = (((torch.arange(n * k) % 11) - 5).to(dtype) / 16).view(n, k)
    storage = torch.full((n, k + pad), float("nan"), device="cuda", dtype=dtype)
    live = storage[:, 1:k + 1].copy_(logical.cuda())
    return logical, live


def check(dtype, k, case):
    offsets, cols, rows, shape = fixture()
    minimum = 256 if case == "gapped" else 64
    plan_cpu = make_hybrid_plan(
        offsets, cols, shape, minimum=minimum, tail_order="csr", compact_tail=True,
        panel_columns=case in ("fused", "gapped"), tail_row_segment_size=16, tail_row_min_run=8,
    )
    assert plan_cpu.tail_segments is not None and plan_cpu.tail_rows.numel()
    assert (plan_cpu.tail_flat_edges is not None) == (case == "gapped")
    options = dict(tail_num_warps=2, tail_segment_num_warps=2, tail_split_features=True,
                   tail_fuse_queues=case in ("fused", "gapped"))
    if case == "row-pairs":
        options["pairs"] = make_row_pairs(plan_cpu).cuda()
    if case == "key-groups":
        options["key_groups"] = make_column_groups(plan_cpu).to("cuda")
        options["key_row_major"] = True
    a_cpu, a = pitched(shape[0], k, 7, dtype)
    b_cpu, b = pitched(shape[1], k, 15, dtype)
    expected = (a_cpu[rows].double() * b_cpu[cols.long()].double()).sum(1).float()
    backing = torch.full((cols.numel() + 2,), 91, dtype=torch.float32, device="cuda")
    out = backing[1:-1]
    plan = plan_cpu.to("cuda")
    fn = bind_sampled_dot_hybrid(a, b, plan, out=out, **options)
    try:
        fn(out=out)
    except TypeError:
        pass
    else:
        raise AssertionError("A bound launch accepted a replacement output")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        out.fill_(float("nan"))
        assert sampled_dot_hybrid(a, b, plan, out=out, **options) is out
        reused = out.clone()
        out.fill_(float("nan"))
        assert fn() is out
        initial = out.clone()
        with torch.cuda.graph(graph, stream=stream):
            assert fn() is out
        a.neg_()
        out.fill_(float("nan"))
        graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    for actual in (reused, initial):
        torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(out.cpu(), -expected, atol=0, rtol=0)
    assert backing[0].item() == backing[-1].item() == 91


def check_rejected_output_and_no_work():
    offsets = torch.arange(9, dtype=torch.int32)
    cols = torch.arange(8, dtype=torch.int32)
    cpu_plan = make_hybrid_plan(offsets, cols, (8, 8), minimum=256)
    plan = cpu_plan.to("cuda")
    a = torch.zeros((8, 2), dtype=torch.float16, device="cuda")
    b = torch.ones_like(a)
    assert plan.nnz == 8
    for out in (a.view(torch.float32).flatten(), plan.tail_cols.view(torch.float32),
                torch.empty(16, device="cuda")[::2]):
        try:
            bind_sampled_dot_hybrid(a, b, plan, out=out)
        except ValueError:
            continue
        raise AssertionError("Accepted a noncontiguous or aliasing SDDMM output")
    for fn in (sampled_dot_hybrid, bind_sampled_dot_hybrid):
        for x, y in ((torch._neg_view(a), b), (a, torch._neg_view(b))):
            try:
                fn(x, y, plan, out=torch.empty(8, device="cuda"))
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted a lazy-negative feature view")

    empty = make_hybrid_plan(torch.zeros_like(offsets), cols[:0], (8, 8)).to("cuda")
    out = torch.empty(0, dtype=torch.float32, device="cuda")
    assert bind_sampled_dot_hybrid(a, b, empty, out=out)() is out


if __name__ == "__main__":
    torch.set_num_threads(2)
    for inputs in itertools.product((torch.float16, torch.bfloat16), (17, 73, 257),
                                    ("fused", "gapped", "row-pairs", "key-groups")):
        check(*inputs)
    check_rejected_output_and_no_work()
    print("24 FP16/BF16 cases passed exact FP64, CSR ordering, alias checks, pitched inputs and alternate-stream graph replay")
