"""Check selected long rows, workspace fallback, epilogues and GPU graph replay."""

from functools import partial
import itertools

import torch

from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (bucket_spmm_tile_k, hybrid_spmm, make_spmm_tiles,
                                pack_spmm_residual_rows, prepare_spmm_weights)
from torch_gpu_optimization.sparse.spmm.sparse_spmm_long_rows import long_row_hybrid_spmm, make_long_row_spmm_plan


def check(degrees, dtype, width, packed, bucketed, prepared):
    rows, inner = len(degrees), max(degrees)
    cpu_offsets = torch.cat((torch.zeros(1, dtype=torch.int32), torch.tensor(degrees).cumsum(0).int()))
    cpu_columns = torch.cat([torch.arange(degree, dtype=torch.int32) for degree in degrees])
    plan = make_spmm_tiles(cpu_offsets, cpu_columns, minimum=0.125, cluster=True, compact=True)
    if packed:
        plan = pack_spmm_residual_rows(cpu_offsets, plan, max_short=8)
    if bucketed:
        plan = bucket_spmm_tile_k(plan)
    partition = make_long_row_spmm_plan(cpu_offsets, plan, min_degree=65, segment_size=32)
    spans = [(row, cpu_offsets[row], cpu_offsets[row + 1]) for row, degree in enumerate(degrees) if degree >= 65]
    for i, (row, start, stop) in enumerate(spans):
        begin, end = partition.row_segments[i:i + 2, 1]
        ranges = partition.segments[begin:end]
        assert partition.row_segments[i, 0] == row
        assert ranges[0, 0] == start and ranges[-1, 1] == stop
        assert torch.equal(ranges[:-1, 1], ranges[1:, 0])
        assert (ranges[:, 1] - ranges[:, 0] <= 32).all()
    assert partition.uses_segments(width)
    assert not make_long_row_spmm_plan(cpu_offsets, plan, min_degree=65, segment_size=32,
                                      max_segments=1).uses_segments(width)
    offsets, columns, plan = cpu_offsets.cuda(), cpu_columns.cuda(), plan.to("cuda")
    selected = partition.to("cuda")
    values = ((torch.arange(len(columns), device="cuda") % 13) - 6).to(dtype) / 8
    dense = (((torch.arange(inner * (width + 3), device="cuda").reshape(inner, width + 3) % 19) - 9)
             .to(dtype)[:, :width] / 16)
    # Preserve a feature pitch wider than the logical output width.
    pitched = torch.empty((inner, width + 3), device="cuda", dtype=dtype)
    pitched[:, :width].copy_(dense)
    dense = pitched[:, :width]
    bias = (torch.arange(width, device="cuda") % 7 - 3).float() / 8
    stride = ((width + 31) // 32) * 32
    target = torch.empty((rows, stride), device="cuda", dtype=torch.float32)
    scratch = torch.empty((selected.segments.shape[0], width), device="cuda", dtype=torch.float32)
    if prepared:
        plan = prepare_spmm_weights(offsets, values, plan)
    opts = dict(output_alignment=32, out=target[:, :width], bias=bias, relu=True,
                small_tail=True, num_warps=2)
    reference = (torch.sparse_csr_tensor(offsets, columns, values.double(), size=(rows, inner),
                                        check_invariants=True) @ dense.double()).float()
    expected = (reference + bias).relu()

    def launch():
        return long_row_hybrid_spmm(offsets, columns, values, dense, plan, selected, workspace=scratch, **opts)

    def assert_result(actual, expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert torch.isnan(target[:, width:]).all()

    target.fill_(float("nan"))
    assert_result(launch(), expected)
    target.fill_(float("nan"))
    fallback = selected._replace(max_workspace_bytes=0)
    assert_result(long_row_hybrid_spmm(offsets, columns, values, dense, plan, fallback,
                                       workspace=scratch, **opts), expected)
    graphs = []
    methods = [launch]
    if packed and bucketed and prepared and width == 67:
        methods += [
            partial(hybrid_spmm, offsets, columns, values, dense, plan,
                    long_row_block_k=tile, long_row_min_degree=65, **opts)
            for tile in (16, 32, 64)
        ]
    for call in methods:
        target.fill_(float("nan"))
        assert_result(call(), expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = call()
        graphs.append((graph, actual))
    dense.neg_()
    for graph, actual in graphs:
        for _ in range(3):
            scratch.fill_(float("nan"))
            target.fill_(float("nan"))
            graph.replay()
            assert_result(actual, (-reference + bias).relu())


if __name__ == "__main__":
    torch.set_num_threads(2)
    mixed = [145, 0, 2, 0, 93, 4] + [12] * 16 + [65, 64, 3, 17, 281]
    for dtype in (torch.float16, torch.bfloat16):
        for config in itertools.product((False, True), repeat=3):
            check(mixed, dtype, 67, *config)
        check([65, 97, 190], dtype, 17, True, True, True)
        check([65], dtype, 1, False, False, False)
    print("26 FP16/BF16 case-method pairs passed exact dyadic FP64 checks and 78 changed-input graph replays")
