# Fused Granite attention residual and RMSNorm on RTX 3080

Both modes use the same SmoothQuant Granite model, packed QKV, fused single-row INT8 projections, fused RoPE, single-row RMSNorm and a dynamic KV cache. The candidate combines the attention residual multiply and add with the following RMSNorm, writing both the BF16 residual and BF16 normalized input. It rounds the attention multiplier result and the combined residual before normalization, preserving the upstream operation order. The final MoE residual and multi-row prefill retain the existing path.

Each mode has 12 timed blocks from three held-out WikiText prompts, with opposite mode order across two processes. Timing uses a 512-token prefix and divides synchronized wall time over 16 predetermined decode tokens by 16. Token selection and sampling are outside the metric.

| Mode | Decode ms/token | Decode peak MiB | CUDA launches over 16 decode steps |
|---|---:|---:|---:|
| Separate residual and single-row RMSNorm | 43.25 | 2510.46 | 20,224 |
| Fused attention residual and RMSNorm | 40.68 | 2510.46 | 19,456 |

The paired latency fell by 5.9%. The Nsight Systems trace showed 768 fewer CUDA launches, matching two eliminated launches for each of 24 layers over 16 decode steps. Peak is the PyTorch allocated-memory high-water mark.

The 51 BF16 logits hashes per run were identical in all four runs. Direct checks also found identical BF16 residual and normalized bits versus separate residual operations and the same fused RMSNorm, across three widths and three scale values. This wrapper is an opt-in experiment for the freshly loaded Granite model in inference mode.

Use `python -m torch_gpu_optimization.granite.benchmarks.granite_qkv_decode_bench --mode fused --layouts dynamic --prefixes 512 --check-steps 16 --fuse-projection --fuse-rope --fuse-rms-norm` with the pinned local model and corpus. Add `--fuse-residual-norm` for the experimental path.
