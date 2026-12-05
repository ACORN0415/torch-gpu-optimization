"""Verify BF16 routing-weight epilogue output before expert summation."""

import torch

from torch_gpu_optimization.granite.granite_direct_experts import _project


@torch.inference_mode()
def main():
    torch.manual_seed(181)
    options = dict(device="cuda", dtype=torch.bfloat16)
    for n, k in ((73, 79), (1024, 512), (1, 1)):
        weight = torch.randn((3, n, k), **options)
        x = torch.randn((3, k), **options)
        ids = torch.tensor([2, 0, 1], device="cuda")
        prob = torch.tensor([0.5, 1, 0.333, 1, 0.0, 1], **options)[::2]
        reference = _project(x, weight, ids, False) * prob[:, None]
        actual = _project(x, weight, ids, False, probabilities=prob.contiguous())
        torch.testing.assert_close(reference.view(torch.int16), actual.view(torch.int16), atol=0, rtol=0)
        print(f"N={n}, K={k}: exact BF16 weighted rows, including zero probability")


if __name__ == "__main__":
    main()
