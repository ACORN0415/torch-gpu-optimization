"""Check a prebound launch on a secondary CUDA stream and through graph replay."""

from itertools import product

import torch

from torch_gpu_optimization.sparse.spmm.sparse_spmm_balance import make_spmm_work_order
from torch_gpu_optimization.sparse.spmm.sparse_spmm_empty_runs import (
    bind_empty_run_hybrid_spmm, make_empty_run_fill_plan,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import synthetic
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (
    bind_hybrid_spmm, bucket_spmm_tile_k, make_spmm_tiles, pack_spmm_residual_rows,
    prepare_spmm_weights,
)


def check(dtype, width, kind, prepared):
    offsets, columns, shape = synthetic("runs", 137, 97)
    plan_cpu = bucket_spmm_tile_k(pack_spmm_residual_rows(
        offsets, make_spmm_tiles(offsets, columns, minimum=0.125, cluster=True, compact=True),
    ))
    values = ((torch.arange(columns.numel()) % 9) - 4).to(dtype) / 8
    dense = ((torch.arange(shape[1] * width) % 11) - 5).to(dtype).reshape(shape[1], width) / 16
    matrix = torch.sparse_csr_tensor(offsets, columns, values.double(), size=shape, check_invariants=True)
    reference = (matrix @ dense.double()).float()
    bias = (torch.arange(width, dtype=torch.float32) % 7 - 3) / 8 if kind == "ordered" else None

    offsets_gpu, columns_gpu, values_gpu, dense_gpu = (t.cuda() for t in (offsets, columns, values, dense))
    plan = plan_cpu.to("cuda")
    if prepared:
        plan = prepare_spmm_weights(offsets_gpu, values_gpu, plan)
    output_stride = ((width + 31) // 32) * 32 if kind == "ordered" else width
    backing = torch.empty((shape[0], output_stride), device="cuda")
    out = backing[:, :width]
    operands = offsets_gpu, columns_gpu, values_gpu, dense_gpu, plan
    if kind == "ordered":
        order = make_spmm_work_order(offsets, plan_cpu).cuda()
        fn = bind_hybrid_spmm(*operands, num_warps=2, out=out, output_alignment=32,
                              bias=bias.cuda(), relu=True, work_order=order, small_tail=True)
    else:
        fill = make_empty_run_fill_plan(offsets, plan_cpu, width, block_elems=1024,
                                        compact_bounds=prepared).to("cuda")
        assert fill.run_rows
        assert fill.bounds.dtype == (torch.int32 if prepared else torch.int64)
        fn = bind_empty_run_hybrid_spmm(*operands, fill, num_warps=2, out=out, small_tail=True,
                                      fuse_run_fill=kind == "fused", prebind_launch=True)

    try:
        fn(out=out)
    except TypeError:
        pass
    else:
        raise AssertionError("A prebound launch must take zero arguments")

    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(side_stream):
        backing.fill_(91)
        out.fill_(float("nan"))
        assert fn() is out
        initial = out.clone()
        with torch.cuda.graph(graph, stream=side_stream):
            assert fn() is out
        dense_gpu.neg_()
        out.fill_(float("nan"))
        graph.replay()
    torch.cuda.current_stream().wait_stream(side_stream)
    if bias is None:
        expected, changed = reference, -reference
    else:
        expected, changed = (reference + bias).relu(), (-reference + bias).relu()
    torch.testing.assert_close(initial.cpu(), expected, atol=0, rtol=0)
    torch.testing.assert_close(out.cpu(), changed, atol=0, rtol=0)
    assert (backing[:, width:] == 91).all()


if __name__ == "__main__":
    torch.set_num_threads(2)
    for args in product((torch.float16, torch.bfloat16), (67, 129), ("ordered", "fused", "separate"), (False, True)):
        check(*args)
    print("24 FP16/BF16 fixed-launch cases passed exact FP64, stride guards and alternate-stream graph replay")
