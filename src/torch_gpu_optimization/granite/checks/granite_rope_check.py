"""Compare fused Q/K RoPE to pinned Transformers, including BF16 result bits."""

import torch
from transformers.models.granitemoe.modeling_granitemoe import apply_rotary_pos_emb

from torch_gpu_optimization.granite.granite_rope import rotary_single


@torch.inference_mode()
def main():
    torch.manual_seed(776)
    for qh, kh, width in ((16, 8, 64), (3, 2, 34), (1, 1, 2)):
        packed = torch.randn((1, 1, qh + 2 * kh, width * 2), device="cuda", dtype=torch.bfloat16)
        q = packed[:, :, :qh, ::2].transpose(1, 2)
        k = packed[:, :, qh:qh + kh, 1::2].transpose(1, 2)
        coeff = torch.randn((1, 1, width * 2), device="cuda")
        cos = coeff.cos().bfloat16()[..., ::2]
        sin = coeff.sin().bfloat16()[..., 1::2]
        for mode in ("random", "signed-zero"):
            if mode == "signed-zero":
                q.fill_(-0.0)
                k.zero_()
            reference = apply_rotary_pos_emb(q, k, cos, sin)
            actual = rotary_single(q, k, cos, sin)
            for out, ref in zip(actual, reference):
                torch.testing.assert_close(out.contiguous().view(torch.int16),
                                           ref.contiguous().view(torch.int16), atol=0, rtol=0)
        print(f"Q={qh}, K={kh}, D={width}: exact BF16 bits", flush=True)


if __name__ == "__main__":
    main()
