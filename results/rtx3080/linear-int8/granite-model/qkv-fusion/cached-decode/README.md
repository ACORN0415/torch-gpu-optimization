# Cached Granite decode on RTX 3080

Each sample prefills one WikiText prefix and forwards 16 predetermined next input tokens using the resulting KV cache. The decode metric divides total synchronized wall time by 16. Token selection, sampling and free-running generation are outside this metric. All modes receive the same prefix and continuation. INT8 modes use the same joint QKV SmoothQuant calibration and differ in whether each Q/K/V projection launches separately or together.

Decode medians in ms/token from 12 blocks per cell. Each mode was run in two opposite process orders, with three held-out offsets and both cache orders within each process.

| Model | Cache | 128-token prefix | 512-token prefix | 2048-token prefix |
|---|---|---:|---:|---:|
| BF16 | Dynamic | 47.35 | 47.23 | 46.81 |
| BF16 | Static | 51.98 | 50.89 | 51.37 |
| Separate INT8 | Dynamic | 58.30 | 59.71 | 58.56 |
| Separate INT8 | Static | 63.14 | 63.43 | 62.63 |
| Fused INT8 | Dynamic | 52.79 | 52.21 | 52.72 |
| Fused INT8 | Static | 56.70 | 56.17 | 58.12 |

At a 512-token prefix, fused dynamic INT8 decoded 12.6% faster than separate dynamic INT8 and 10.5% slower than BF16. Its eager decode peak was 2510.46 MiB, 71.25 MiB below BF16 dynamic. These are PyTorch allocated bytes. They exclude reserved and off-allocator memory. Final KV storage is 6.75, 24.75 and 96.75 MiB across prefix lengths for all original layouts. Static capacity was set to the exact final length.

For each model and prefix, the quality check compares static with dynamic logits at prefill and the first two forced decode steps. All checked argmaxes agreed. Logits differed, with relative L2 reaching 16.78% in the INT8 modes. Static and dynamic differ in effective mask shape and SDPA dispatch, in addition to their storage strategy.

The Nsight captures profile the 16 decode steps following a 512-token prefix. The dynamic paths used FlashAttention split-KV kernels, while fused static used the memory-efficient CUTLASS attention kernel. QKV fusion cut quantization and INT8 projection calls from 1,536 to 768 each per 16-token block. All of these captures were separate from the timing runs.

## Append-only prefix views

The experimental cache allocates K/V capacity once and copies only new states into the backing tensors. It supplies live-prefix views to attention. This path uses the fused INT8 model and is scoped to eager append-only decode without batch reordering or offload. Both layouts retain the same final capacity for these experiments.

| Prefix tokens | Dynamic ms/token | Prefix views ms/token | Dynamic decode peak MiB | Prefix views decode peak MiB |
|---|---:|---:|---:|---:|
| 512 | 52.80 | 52.29 | 2510.46 | 2510.12 |
| 2048 | 52.25 | 52.64 | 2583.96 | 2582.12 |

The results use 12 blocks per cell from two processes with reversed layout ordering. Logits matched the dynamic cache exactly at prefill and the first two decode steps in all 36 checks. The 512-token Nsight captures showed the same 768 FlashAttention kernels in both processes. Cache concatenation was replaced by copies. The total observed concat-kernel count dropped by 768 and the direct-copy count rose by 768 across 16 decode steps. The total launch count stayed the same. No hardware-bandwidth measurement is inferred from these counts. The default cache remains dynamic.

Reproduce the prefix-view comparison with `python -m torch_gpu_optimization.granite.benchmarks.granite_qkv_decode_bench --mode fused --layouts dynamic prefix --prefixes 512 2048` and the pinned model and corpus from the parent experiment.

[Single-launch K/V append comparison and direct buffer validation](fused-kv-copy/)

[Fused single-row quantization and projection on cached Granite decode](fused-single-projection/)

[Fused single-token RoPE with exact BF16 output comparison](fused-rope/)

[Single-row RMSNorm fusion on the optimized Granite decode path](fused-rms-norm/)

[Fused attention residual and post-attention RMSNorm](fused-residual-norm/)

[MoE residual and next-layer RMSNorm fusion with a matched loop](interlayer-residual-norm/)

[Direct BF16 expert reads versus gathered batched and grouped expert backends](direct-bf16-experts/)

[Single-row BF16 vocabulary projection and scaled output](fused-lm-head/)
