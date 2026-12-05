"""Measure BF16 agreement of the single-row Granite RMSNorm kernel."""

import torch
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeRMSNorm

from torch_gpu_optimization.granite.granite_rms_norm import DecodeRMSNorm


@torch.inference_mode()
def main():
    torch.manual_seed(731)
    for width in (73, 1024, 8192):
        base = GraniteMoeRMSNorm(width).to(device="cuda", dtype=torch.bfloat16)
        base.weight.copy_(torch.rand_like(base.weight) + 0.5)
        fused = DecodeRMSNorm(base.eval())
        assert fused.training == base.training
        max_abs = torch.zeros((), device="cuda")
        max_rel = torch.zeros((), device="cuda")
        different = torch.zeros((), device="cuda", dtype=torch.int64)
        inputs = torch.randn((65, width), dtype=torch.bfloat16, device="cuda")
        inputs[0].zero_()
        inputs[1, ::2] *= 32
        for x in inputs.split(1):
            ref, actual = base(x), fused(x)
            difference = (ref.float() - actual.float()).abs()
            max_abs = torch.maximum(max_abs, difference.amax())
            max_rel = torch.maximum(max_rel, (difference / ref.float().abs().clamp_min(1e-8)).amax())
            different += (ref.view(torch.int16) != actual.view(torch.int16)).sum()
            torch.testing.assert_close(actual, ref, atol=0.0, rtol=0.008)
        for residual, update in zip(inputs[:8].split(1), inputs[8:16].split(1)):
            for scale in (0.22, 0.1, 1.0):
                expected = residual + update * scale
                combined, normalized = fused.add_scaled(residual, update, scale)
                torch.testing.assert_close(combined.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0)
                torch.testing.assert_close(normalized.view(torch.int16), fused(expected).view(torch.int16),
                                           atol=0, rtol=0)
                torch.testing.assert_close(normalized, base(expected), atol=0, rtol=0.008)
        torch.testing.assert_close(fused(inputs), base(inputs), atol=0, rtol=0)
        combined, normalized = fused.add_scaled(inputs, inputs, 0.22)
        torch.testing.assert_close(combined, inputs + inputs * 0.22, atol=0, rtol=0)
        torch.testing.assert_close(normalized, base(combined), atol=0, rtol=0)
        print(f"width={width} rows=65 different_bits={different.item()} "
              f"max_abs={max_abs.item()} max_relative={max_rel.item()} residual_pairs_exact=24", flush=True)


if __name__ == "__main__":
    main()
