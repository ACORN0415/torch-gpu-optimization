"""Compare fused and separate KV writes with strided CUDA BF16 input views."""

import torch

from torch_gpu_optimization.granite.granite_visible_cache import PrefixLayer


@torch.inference_mode()
def main():
    torch.manual_seed(124)
    for batch, heads, width in ((1, 8, 64), (2, 3, 33), (1, 1, 1)):
        separate, fused = PrefixLayer(9), PrefixLayer(9, fuse_copy=True)
        for tokens in (2, 1, 1):
            k = torch.randn((batch, tokens, heads, 2 * width), device="cuda", dtype=torch.bfloat16)
            v = torch.randn_like(k)
            k = k[..., ::2].transpose(1, 2)
            v = v[..., 1::2].transpose(1, 2)
            for candidate, expected in zip(fused.update(k, v), separate.update(k, v)):
                torch.testing.assert_close(candidate, expected, atol=0, rtol=0)
        print(f"B={batch}, H={heads}, D={width}: strided KV writes match exactly")
    k = torch.ones((1, 2, 1, 4), device="cuda", dtype=torch.bfloat16)
    for v in (k.cpu(), k.float()):
        layer = PrefixLayer(2, fuse_copy=True)
        got_k, got_v = layer.update(k, v)
        torch.testing.assert_close(got_k, k, atol=0, rtol=0)
        torch.testing.assert_close(got_v, v, atol=0, rtol=0)
    print("Mixed device and dtype inputs use the separate-copy fallback.")


if __name__ == "__main__":
    main()
