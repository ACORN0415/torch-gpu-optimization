import torch

from torch_gpu_optimization.linear.linear_gemv_split import linear_gemv_split, prepare_gemv_split
from torch_gpu_optimization.linear.linear_splitk import pack_linear_rows
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    torch.manual_seed(91)
    for dtype in (torch.float16, torch.bfloat16):
        a = torch.randint(-2, 3, (1, 259), device="cuda").to(dtype)
        w = torch.randint(-2, 3, (5, 259), device="cuda").to(dtype)
        packed = pack_linear_rows(w)
        out = a.new_empty((1, 5))
        for splits in (1, 128):
            for fast_bulk in (False, True):
                for stages in (None, 2, 4):
                    config = dict(splits=splits, rows_per_cta=2, block_k=128, num_warps=2,
                                  loop_stages=stages, fast_bulk=fast_bulk, out=out)
                    run = prepare_gemv_split(a, packed, **config)
                    ref = (a.double() @ w.double().T).to(dtype)
                    assert run() is out
                    torch.testing.assert_close(out, ref, atol=0, rtol=0)
                    assert linear_gemv_split(a, packed, **config) is out
                    torch.testing.assert_close(out, ref, atol=0, rtol=0)
                    graph, _ = capture(run)
                    a.neg_()
                    out.fill_(float("nan"))
                    graph.replay()
                    torch.testing.assert_close(out, -ref, atol=0, rtol=0)
        print(dtype, "all masked/bulk, direct/empty-split and pipelined graph checks passed")
    for stages in (0, 5, 2.5, True):
        for method in (linear_gemv_split, prepare_gemv_split):
            try:
                method(a, packed, loop_stages=stages)
            except ValueError as error:
                assert "pipeline depth" in str(error)
            else:
                raise AssertionError(stages)
    print("Invalid loop pipeline depths rejected by both APIs.")


main()
