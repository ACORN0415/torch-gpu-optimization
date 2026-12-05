"""Check the single-token W8A16 prototype against ordered grouped GEMM."""

from unittest.mock import patch

import torch

from torch_gpu_optimization.granite import granite_decode_gemv
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.moe_quantization import quantize_expert_weights


@torch.inference_mode()
def main():
    torch.manual_seed(549)
    for dtype in (torch.float16, torch.bfloat16):
        a = torch.randn((1, 65), device="cuda", dtype=dtype)
        up, up_scale = quantize_expert_weights(
            torch.randn((5, 65, 142), device="cuda", dtype=dtype) * 0.125)
        down, down_scale = quantize_expert_weights(
            torch.randn((5, 71, 65), device="cuda", dtype=dtype) * 0.125)
        scales = (up_scale, down_scale)
        for ids in ([[4]], [[4, 0, 4, 1]]):
            expert_ids = torch.tensor(ids, device="cuda", dtype=torch.long)
            probs = torch.randn(expert_ids.shape, device="cuda").softmax(-1)
            args = (a, up, down, expert_ids, probs)
            kwargs = dict(weight_scales=scales, fused_swiglu=True, route_kernel_sort=True)
            for variant, atol, rtol in ((True, 0.003, 0.004), ("ordered", 0, 0)):
                with patch.object(granite_decode_gemv, "single_token", wraps=granite_decode_gemv.single_token) as dispatch:
                    moe_forward(*args, **kwargs, single_token_gemv=variant)
                    dispatch.assert_called_once_with(*args[:3], scales, *args[3:], ordered=variant == "ordered")
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = moe_forward(*args, **kwargs, single_token_gemv=variant)
                for _ in range(2):
                    expert_ids.add_(1).remainder_(5)
                    probs.copy_(probs.roll(1, 1))
                    graph.replay()
                    torch.testing.assert_close(out, moe_forward(*args, **kwargs), atol=atol, rtol=rtol)
                batched = (a.repeat(2, 1), up, down, expert_ids.repeat(2, 1), probs.repeat(2, 1))
                torch.testing.assert_close(
                    moe_forward(*batched, **kwargs, single_token_gemv=variant),
                    moe_forward(*batched, **kwargs), atol=0, rtol=0,
                )
    hidden = (1 << 17) + 1
    a = torch.zeros((1, hidden), device="cuda", dtype=torch.float16)
    up = torch.zeros((1, hidden, 2), device="cuda", dtype=torch.int8)
    down = torch.zeros((1, 1, hidden), device="cuda", dtype=torch.int8)
    ids = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    kwargs = dict(weight_scales=(torch.ones((1, 2), device="cuda"),
                                 torch.ones((1, hidden), device="cuda")), fused_swiglu=True)
    with patch.object(granite_decode_gemv, "single_token") as dispatch:
        result = moe_forward(a, up, down, ids, ids.float().fill_(1), **kwargs, single_token_gemv=True)
        dispatch.assert_not_called()
    torch.testing.assert_close(result, a, atol=0, rtol=0)
    print("Both variants passed FP16/BF16 odd dimensions, changed-route replay, and multi-token fallback.")


if __name__ == "__main__":
    main()
