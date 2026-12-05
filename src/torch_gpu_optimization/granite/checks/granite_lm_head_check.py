"""Measure numerical agreement of single-row BF16 scaled logits."""

import torch

from torch_gpu_optimization.granite.granite_lm_head import scaled_lm_head


@torch.inference_mode()
def main():
    torch.manual_seed(717)
    for n, k in ((73, 79), (49155, 1024), (129, 4096)):
        module = torch.nn.Linear(k, n, bias=False, device="cuda", dtype=torch.bfloat16).eval()
        x = torch.randn((1, 1, k), device="cuda", dtype=torch.bfloat16)
        ref = module(x) / 6.0
        actual = scaled_lm_head(x, module, 6.0)
        diff = (ref.float() - actual.float()).abs()
        fallback = scaled_lm_head(x, module, 0.0)
        torch.testing.assert_close(fallback, module(x) / 0.0, atol=0, rtol=0, equal_nan=True)
        torch.testing.assert_close(actual, ref, atol=0.016, rtol=0.008)
        print(f"N={n}, K={k}, max_abs={diff.max().item()}, exact_bits="
              f"{int((ref.view(torch.int16) == actual.view(torch.int16)).sum())}/{n}, "
              f"argmax_match={bool(ref.argmax() == actual.argmax())}", flush=True)


if __name__ == "__main__":
    main()
