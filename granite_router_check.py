"""Check BF16 routing probabilities and deterministic expert tie handling."""

import torch

from granite_router import select_experts


@torch.inference_mode()
def main():
    torch.manual_seed(38)
    for experts, top_k in ((1, 1), (17, 5), (32, 8), (256, 11)):
        logits = (torch.randperm(experts, device="cuda") - experts // 2).bfloat16().view(1, experts)
        values, expected = logits.float().topk(top_k, -1)
        ids, probs = select_experts(logits, top_k)
        torch.testing.assert_close(ids, expected, atol=0, rtol=0)
        torch.testing.assert_close(probs, values.softmax(-1).bfloat16(), atol=0, rtol=0.008)
        print(f"experts={experts}, top_k={top_k}: matches distinct-score reference")
    logits = torch.zeros((1, 32), device="cuda", dtype=torch.bfloat16)
    logits[:, :4] = -0.0
    ids, probs = select_experts(logits, 8)
    torch.testing.assert_close(ids, torch.arange(8, device="cuda").view(1, 8), atol=0, rtol=0)
    torch.testing.assert_close(probs, torch.full_like(probs, 0.125), atol=0, rtol=0)
    print("Equal scores, including signed zeros, select the lowest IDs.")


if __name__ == "__main__":
    main()
