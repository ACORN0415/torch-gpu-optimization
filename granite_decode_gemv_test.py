"""Check the single-token W8A16 prototype against ordered grouped GEMM."""

import torch

from moe_forward import moe_forward
from moe_quantization import quantize_expert_weights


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
                moe_forward(*args, **kwargs, single_token_gemv=variant)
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
    print("Both variants passed FP16/BF16 odd dimensions, changed-route replay, and multi-token fallback.")


if __name__ == "__main__":
    main()
