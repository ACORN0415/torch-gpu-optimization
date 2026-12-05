"""Check BF16 routing probabilities and deterministic expert tie handling."""

import torch

from torch_gpu_optimization.granite.granite_router import project_and_select, select_experts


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
    logits = torch.full((1, 17), -0.5, device="cuda", dtype=torch.bfloat16)
    logits[:, 15], logits[:, 9], logits[:, 14] = 0.75, 0.5, 0.5
    ids, probs = select_experts(logits, 2)
    torch.testing.assert_close(ids, torch.tensor([[15, 9]], device="cuda"), atol=0, rtol=0)
    torch.testing.assert_close(probs, torch.tensor([[.75, .5]], device="cuda").softmax(-1).bfloat16(),
                               atol=0, rtol=0)
    print("Nonzero cutoff ties select the lower ID even with a padded expert tile.")
    for experts, width, k in ((17, 73, 5), (32, 1024, 8), (64, 2048, 8)):
        options = dict(device="cuda", dtype=torch.bfloat16)
        x = torch.randn((1, width), **options)
        w = torch.randn((experts, width), **options) / width**0.5
        baseline, baseline_probs = select_experts(torch.nn.functional.linear(x, w), k)
        ids, probs = project_and_select(x, w, k)
        torch.testing.assert_close(ids, baseline, atol=0, rtol=0)
        torch.testing.assert_close(probs, baseline_probs, atol=0, rtol=0.008)
        print(f"Projection E={experts}, D={width}, K={k}: selected experts match")


if __name__ == "__main__":
    main()
