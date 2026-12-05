# Fused single-token Q/K RoPE on RTX 3080

Both Granite modes use SmoothQuant, packed INT8 QKV, fused single-row INT8 projections and a dynamic KV cache. The experimental mode replaces the standard Q/K RoPE elementwise sequence with one Triton kernel per layer for batch-one, single-token BF16 inputs. It rounds each of the two products to BF16 before adding, matching the pinned Transformers implementation. Prefill retains upstream RoPE. The final dispatch also falls back for unsupported coefficient formats.

The benchmark uses 512-token WikiText prefixes and 16 fixed decode tokens. Each median pools 12 synchronized blocks over three prompts, two processes and opposite mode orders. Token selection and sampling are outside the timing scope.

| RoPE mode | Decode ms/token | Decode peak MiB | CUDA launches in 16-token trace |
|---|---:|---:|---:|
| Upstream | 49.62 | 2510.46 | 29,168 |
| Fused Q/K | 46.14 | 2510.46 | 25,712 |

The paired latency reduction is 7.0%. Nsight Systems recorded 384 fused RoPE launches across 24 layers and 16 decode tokens. Overall, the captured path runs 3,456 fewer CUDA kernels. Peak is the PyTorch allocated-memory high-water mark.

Across all four runs the 51 BF16 logits hashes per run agreed, including prefill and every forced decode token for each prompt. The direct RoPE check compares BF16 bits using strided channel views, unequal Q/K head counts, non-power-of-two widths and signed zeros. This is an opt-in decode experiment.

Reproduce with `python -m torch_gpu_optimization.granite.benchmarks.granite_qkv_decode_bench --mode fused --layouts dynamic --prefixes 512 --check-steps 16 --fuse-projection` and the pinned Granite model and WikiText corpus. Add `--fuse-rope` for the fused Q/K path. Run `python -m torch_gpu_optimization.granite.checks.granite_rope_check` for the direct comparison.
