# Single-row Granite RMSNorm on RTX 3080

Both modes use Granite with SmoothQuant, packed INT8 QKV, fused single-row INT8 projections, fused Q/K RoPE and a dynamic KV cache. The candidate replaces the 49 decoder RMSNorm operations during single-row BF16 inference with one launch each. It computes the variance in FP32 and preserves the upstream BF16 rounding before applying the learned weight. Other shapes, including prefill, use the upstream norm.

Each mode has 12 timed blocks from three held-out prompts with opposite mode orders in two processes. Timing uses a 512-token prefix and divides synchronized wall time for 16 predetermined decode tokens by 16. Token selection and sampling are outside the benchmark.

| Mode | Decode ms/token | Decode peak MiB | CUDA launches over 16 steps |
|---|---:|---:|---:|
| Upstream RMSNorm | 46.07 | 2510.46 | 25,712 |
| Fused RMSNorm | 42.80 | 2510.46 | 20,224 |

The paired decode latency fell by 7.1%. Nsight Systems recorded 784 fused RMSNorm launches, corresponding to 49 norms per decode token. The total CUDA kernel count fell by 5,488. The PyTorch allocator peak was the same at reported precision.

All four runs produced identical BF16 logits hashes at all 51 recorded positions per run. The direct check also found zero differing BF16 bits across 65 rows at each of widths 73, 1024 and 8192. Different FP32 reduction orders can round differently for other inputs, so these results establish exactness on the tested cases. The mode remains opt-in.

Reproduce with `python -m torch_gpu_optimization.granite.benchmarks.granite_qkv_decode_bench --mode fused --layouts dynamic --prefixes 512 --check-steps 16 --fuse-projection --fuse-rope` and the pinned Granite checkpoint and WikiText corpus. Add `--fuse-rms-norm` to select the candidate. Run `python -m torch_gpu_optimization.granite.checks.granite_rms_norm_check` for the direct check.
