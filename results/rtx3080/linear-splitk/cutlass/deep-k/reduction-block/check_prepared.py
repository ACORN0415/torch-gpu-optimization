import torch

from torch_gpu_optimization.linear.linear_splitk import linear_splitk, prepare_deep_splitk
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    torch.manual_seed(87)
    torch.backends.cuda.matmul.allow_tf32 = False
    for dtype in (torch.float16, torch.bfloat16):
        m, n, k = 3, 67, 4099
        a = (torch.randint(-2, 3, (m, k), device="cuda") * 0.125).to(dtype)
        w = (torch.randint(-2, 3, (n, k), device="cuda") * 0.125).to(dtype)
        bias = (torch.randint(-2, 3, (n,), device="cuda") * 0.125).to(dtype)
        skip = torch.full((m, n + 7), 0.25, dtype=dtype, device="cuda")[:, 2:n + 2]
        storage = torch.full((m, n + 5), 97, device="cuda", dtype=dtype)
        out = storage[:, 1:n + 1]
        def reference():
            accum = (a.float() @ w.float().T + bias.float()).to(dtype)
            return (torch.nn.functional.gelu(accum, approximate="tanh").float() + skip.float()).to(dtype)
        for block in (16, 32, 64, 128, 256):
            def run():
                return linear_splitk(a, w, splits=128, tile_n=32, tile_k=64, out=out,
                                     bias=bias, gelu="tanh", residual=skip, compact_splits=True,
                                     reduction_block=block)
            assert run() is out
            torch.testing.assert_close(out, reference(), atol=0.004, rtol=0.012)
            graph, _ = capture(run)
            a.neg_()
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, reference(), atol=0.004, rtol=0.012)
            prepared = prepare_deep_splitk(a, w, splits=128, out=out, reduction_block=block)
            assert prepared() is out
            torch.testing.assert_close(out, (a.double() @ w.double().T).to(dtype), atol=0, rtol=0)
            graph, _ = capture(prepared)
            a.neg_()
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, (a.double() @ w.double().T).to(dtype), atol=0, rtol=0)
            assert (storage[:, 0] == 97).all() and (storage[:, n + 1:] == 97).all()
        print(dtype, "all blocks passed compact active splits, pitched output, fused epilogue and graph replay")
    for invalid in (8, 24, 512, True):
        for config in (linear_splitk, prepare_deep_splitk):
            try:
                config(a, w, reduction_block=invalid)
            except ValueError as e:
                assert "reduction block" in str(e)
            else:
                raise AssertionError((config, invalid))
    print("Invalid reduction blocks rejected by both APIs.")


main()
