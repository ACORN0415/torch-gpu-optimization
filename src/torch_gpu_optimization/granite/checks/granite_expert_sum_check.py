"""Check local expert summation, residual rounding and fused RMSNorm."""

import torch
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeRMSNorm

from torch_gpu_optimization.granite.granite_rms_norm import DecodeRMSNorm


@torch.inference_mode()
def main():
    torch.manual_seed(155)
    options = dict(device="cuda", dtype=torch.bfloat16)
    for count, width in ((3, 73), (8, 1024), (16, 2048), (17, 73)):
        norm = DecodeRMSNorm(GraniteMoeRMSNorm(width).to(**options).eval())
        residual = torch.randn((1, 1, width), **options)
        rows = torch.randn((count, width), **options)
        for scenario in ("random", "cancellation"):
            if scenario == "cancellation":
                rows[0].fill_(2**28)
                rows[1].fill_(1)
                rows[2].fill_(-2**28)
            reference = norm.add_scaled(residual, rows.sum(0).view_as(residual), 0.22)
            fused = norm.add_scaled_experts(residual, rows, 0.22)
            differences = [
                int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())
                for a, b in zip(reference, fused)
            ]
            if count > 16:
                assert differences == [0, 0]
            print(f"E={count}, width={width}, {scenario}: residual/norm differing bits {differences}",
                  flush=True)


if __name__ == "__main__":
    main()
