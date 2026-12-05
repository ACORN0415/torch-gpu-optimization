# Fused Granite QKV on RTX 3080

Both SmoothQuant paths quantize the query, key, value and attention output projections in all 24 Granite layers. The QKV weight matrices use the joint channel maximum for calibration and the same per-output-channel quantization rule. The fused path packs QKV weights offline, quantizes shared activations once, computes the packed projection, and splits the output before RoPE and SDPA. The output projection remains independent.

Both INT8 paths gave identical recorded quality results across the same held-out WikiText windows. These include perplexity 12.8230, all 6,144 recorded next-token argmax choices, and all 96 greedy generated tokens. The dedicated cache check used 16- and 128-token prefills followed by two forced decode steps with identical input tokens. The logits and every layer's resulting key and value cache matched exactly.

Nsight Systems captured five 512-token prefill calls per INT8 mode. The two INT8 kernels each ran 96 times per forward with separate projections and 48 times with fusion. The total number of recorded CUDA kernels per forward fell from 3,358 to 3,262.

Timing is synchronized no-cache prefill and returns the last logits only. The INT8 columns aggregate 54 observations per length and mode from two opposite execution orders. The BF16 reference is a single independent follow-up process with 27 observations per length. Peak and resident memory are PyTorch allocator measurements. Weight preparation is offline. The cache check is a correctness test; these results do not time autoregressive generation.

| Mode | 16 tokens ms | 128 tokens ms | 512 tokens ms | Resident MiB | 512-token peak MiB |
|---|---:|---:|---:|---:|---:|
| BF16 | 64.54 | 66.05 | 65.11 | 2556.43 | 2592.78 |
| Separate INT8 QKV | 74.74 | 77.96 | 76.65 | 2485.37 | 2521.72 |
| Fused INT8 QKV | 68.27 | 69.07 | 68.17 | 2485.18 | 2521.53 |

Run the Granite model benchmark with `--mode smooth --qkv separate` and `--mode smooth --qkv fused`. Run `python -m torch_gpu_optimization.granite.checks.granite_qkv_parity --model <local-model>` for the cache test.

[Cached decode comparison with dynamic, static and append-only layouts](cached-decode/)
