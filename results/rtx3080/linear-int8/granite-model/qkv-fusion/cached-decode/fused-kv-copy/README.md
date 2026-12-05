# Fused K/V append on RTX 3080

Both modes run the same SmoothQuant fused-QKV Granite model and use the same fixed-capacity cache with views over initialized tokens. The candidate combines the two K/V append copies for one decode token into a single Triton kernel. Prefill retains the separate copies. BF16 inference with single-token, matched-shape inputs on one CUDA device is the specialization. Other inputs use the original copies.

The timed entries below are pooled medians of 12 blocks per layout and prefix with three held-out prompts and two opposite execution orders. Every block uses 16 forced-token forward passes and reports synchronized block time divided by 16. Peak memory is the PyTorch allocator peak over those 16 steps. Benchmark provenance identifies the measured source; the subsequent guard and direct copy check are in the source tree.

| Prefix length | Separate writes ms/token | Fused write ms/token | Decode peak MiB, both |
|---|---:|---:|---:|
| 512 | 52.23 | 52.36 | 2510.12 |
| 2048 | 52.32 | 52.92 | 2582.12 |

All 204 logit checks matched exactly, covering each prefix, all 16 forced steps, both processes and all three prompts. The accuracy reference is the prefix cache with separate writes. The direct check compares cache contents for BF16 views with non-unit strides, nonzero offsets, odd hidden width, and multiple batch/head shapes. Mixed device and dtype checks exercise the separate-copy fallback.

At a 512-token prefix, Nsight Systems recorded 768 K/V copy launches for 16 decode tokens with separate writes and 384 fused copy launches. Total CUDA kernel count fell from 29,936 to 29,552. This did not translate into end-to-end latency or peak allocator savings. Dynamic cache remains the default, and this cache copy variant is opt-in.

Reproduce with `python -m torch_gpu_optimization.granite.benchmarks.granite_qkv_decode_bench --mode fused --layouts prefix prefix-fused --prefixes 512 2048 --check-steps 16` and the pinned model and corpus. Run `python -m torch_gpu_optimization.granite.checks.granite_kv_copy_check` for direct buffer validation.
