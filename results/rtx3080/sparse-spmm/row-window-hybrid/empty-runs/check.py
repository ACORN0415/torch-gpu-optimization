"""Validate selective and fused run initialization against a CPU FP64 CSR product."""

import itertools
from functools import partial

import torch

from torch_gpu_optimization.sparse.spmm.sparse_spmm_empty_runs import (
    bind_empty_run_hybrid_spmm, empty_run_hybrid_spmm, make_empty_run_fill_plan,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import synthetic
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (
    bucket_spmm_tile_k, make_spmm_tiles, pack_spmm_residual_rows, prepare_spmm_weights,
)


def check(pattern, width, dtype, packed, fused):
    if pattern == "empty":
        offsets = torch.zeros(122, dtype=torch.int32)
        columns = torch.empty(0, dtype=torch.int32)
        shape = (121, 17)
    else:
        offsets, columns, shape = synthetic(pattern, 101, 29)
    base = make_spmm_tiles(offsets, columns, minimum=0.125, cluster=True, compact=True)
    if packed:
        base = bucket_spmm_tile_k(pack_spmm_residual_rows(offsets, base))
    cpu_plan = make_empty_run_fill_plan(offsets, base, width, block_elems=1024)
    empty = offsets.diff() == 0
    active_run = pattern in ("empty", "runs") and packed
    if active_run:
        assert cpu_plan.run_rows > 0
    values = ((torch.arange(columns.numel()) % 13) - 6).to(dtype) / 8
    dense = (((torch.arange(shape[1] * width) % 19) - 9).to(dtype) / 16).view(shape[1], width)
    matrix = torch.sparse_csr_tensor(offsets, columns, values.double(), size=shape, check_invariants=True)
    reference = (matrix @ dense.double()).to(dtype).cuda()
    dense = dense.cuda()
    offsets, columns, values = offsets.cuda(), columns.cuda(), values.cuda()
    plan = prepare_spmm_weights(offsets, values, base.to("cuda"))
    empty_runs = cpu_plan.to("cuda")
    storage = torch.empty(shape[0] * width + 2, dtype=dtype, device="cuda")
    out = storage[1:-1].view(shape[0], width)

    inputs = offsets, columns, values, dense, plan, empty_runs
    options = dict(out=out, output_dtype=dtype, small_tail=True, num_warps=2)
    invoke = (bind_empty_run_hybrid_spmm(*inputs, fuse_run_fill=True, **options) if fused
              else partial(empty_run_hybrid_spmm, *inputs, **options))
    if fused:
        try:
            invoke(output_alignment=32)
        except TypeError:
            pass
        else:
            raise AssertionError("Expected a bound SpMM call to reject overrides")

    def verify(actual, expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert not actual[empty].count_nonzero().item()
        assert storage[0] == storage[-1] == 42

    storage.fill_(42)
    out.fill_(float("nan"))
    verify(invoke(), reference)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = invoke()
    dense.neg_()
    out.fill_(float("nan"))
    graph.replay()
    verify(result, -reference)


if __name__ == "__main__":
    torch.set_num_threads(2)
    for args in itertools.product(("runs", "dispersed", "empty"), (67, 129),
                                  (torch.float16, torch.bfloat16), (False, True), (False, True)):
        check(*args)
    print("48 FP16/BF16 case-method pairs passed exact FP64 reference, guard and changed-input graph checks")
