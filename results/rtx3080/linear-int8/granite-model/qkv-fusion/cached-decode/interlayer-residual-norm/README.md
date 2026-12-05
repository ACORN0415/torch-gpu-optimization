# Cross-layer Granite residual and RMSNorm fusion on RTX 3080

The experimental single-token loop passes both the rounded residual and the normalized input between successive layers. It fuses the scaled MoE residual with the following layer's input RMSNorm, or with the model's final RMSNorm after the last decoder layer. It retains the existing prefill entry point. It targets eager batch-one inference and does not provide the general Transformers output-capture and hook interface.

The matched control uses the same explicit loop, attention and cache, and performs MoE residual scaling and addition separately before the next norm. Both modes already have the previous QKV, single-row projection, RoPE, RMSNorm and post-attention residual optimizations enabled.

Each mode has 12 timed blocks from three held-out prompts and two opposite process orders. Each block uses a 512-token prefix and 16 forced decode tokens. Timing is synchronized elapsed time divided by 16, excluding token selection and sampling.

| Mode | Decode ms/token | Decode peak MiB | CUDA launches over 16 steps |
|---|---:|---:|---:|
| Matched loop, separate residual and norm | 42.14 | 2510.47 | 19,456 |
| Matched loop, fused across layers | 40.93 | 2510.47 | 18,688 |

This is a 2.9% paired latency reduction. Nsight Systems recorded 768 fewer launches, two for each of 24 boundaries per decode token. Both orders improved in their own process-level medians.

All 51 BF16 logits hashes matched in both orders and in a separate run using the normal model loop. The sample covers prefill and every forced decode step for all three prompts. The normal-loop run is an independent numerical control and is not pooled with the matched runtime comparison.

Use `python -m torch_gpu_optimization.granite.benchmarks.granite_qkv_decode_bench --mode fused --layouts dynamic --prefixes 512 --check-steps 16 --fuse-projection --fuse-rope --fuse-rms-norm --fuse-residual-norm` with the pinned local model and corpus. Select `--interlayer control` or `--interlayer fused` for the matched loop, or `--interlayer off` for the normal model loop.
