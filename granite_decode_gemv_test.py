"""Check the single-token W8A16 prototype against ordered grouped GEMM."""

import torch

from granite_decode_gemv import single_token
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
            single_token(a, up, down, scales, expert_ids, probs)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = single_token(a, up, down, scales, expert_ids, probs)
            for _ in range(2):
                expert_ids.add_(1).remainder_(5)
                probs.copy_(probs.roll(1, 1))
                graph.replay()
                torch.testing.assert_close(out, moe_forward(*args, **kwargs), atol=0.003, rtol=0.004)
    print("FP16/BF16, odd dimensions, top-1/duplicate IDs, and changed-route graph replay passed.")


if __name__ == "__main__":
    main()
