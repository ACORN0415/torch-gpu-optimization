# Fused routing weight in the Granite down projection

Both paths use the same pinned Granite model, indexed resident BF16 expert weights and fused gate/up SwiGLU. The candidate applies the routing probability during the down-projection store. It rounds the dot product to BF16 first, multiplies by the BF16 probability in FP32, then rounds the weighted output to BF16 on the store. The final expert sum uses the same PyTorch operation in both paths.

Each path has 18 synchronized decode blocks from three WikiText prompts in one warmed process. Both execution orders alternate for every prompt. A block processes 16 predetermined tokens after a 512-token prefix, and block duration is divided by 16. The mode does not alter prefill.

| Expert path | Median ms/token | Decode peak MiB | CUDA launches per 16-token trace |
|---|---:|---:|---:|
| Separate routing multiplication | 22.67 | 2510.47 | 7,552 |
| Fused routing multiplication | 22.23 | 2510.47 | 7,168 |

The pooled latency reduction was 1.9%. Nsight Systems observed 384 fewer launches, one per layer per token for 24 layers and 16 steps. The PyTorch allocator peak was unchanged at reported precision.

All 51 logits comparisons matched bitwise. The direct epilogue check additionally verifies BF16 weighted rows before summation with odd tails, a non-contiguous probability view and a zero probability. These results cover the pinned checkpoint and measured RTX 3080 configuration.

Use the direct expert benchmark from the parent report with `--paired-experts --paired-down`. For standalone comparison start with `--fuse-expert-gate` and add `--fuse-expert-down-weight` for the candidate. Run `python -m torch_gpu_optimization.granite.checks.granite_down_weight_check` to verify the weighted rows directly.
