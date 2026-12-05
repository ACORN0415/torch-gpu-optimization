# Matched RTX 3080 and RTX 4090 INT8 MoE

Both runs used the clean source revision `58299801efbabf132af7591abb35a7dda8bba2f5`, Python 3.10.12, PyTorch 2.14.1+cu126, and Triton 3.8.0. The fixture hash and the input hashes across all 72 rows matched. The harness checked all configurations against the default output. The runs used driver 610.88 on the RTX 3080 and 560.28.03 on the RTX 4090, and the 4090 was shared with other workloads. Absolute timings describe these two environments. The benchmark covers the project's INT8 expert forward with precomputed routing.

## Tile ranking

The tiles had the same CUDA Graph winners on both GPUs in all eight conditions. The 16-row tile led through 256 tokens, and the 32-row tile led at 1,024 tokens, for both routing distributions. The 4090 wall timings were much closer between tiles through 256 tokens (within 4 µs per condition). At 1,024 tokens the 32-row tile also led on 4090 wall time, with 128.31 µs balanced and 131.09 µs skewed. Peak temporary allocation was identical across all tiles and both GPUs for each matched workload.

Each entry is the median GPU time in µs during batched CUDA Graph replay. D, S, and M denote the default (64-row), small (16-row), and medium (32-row) tiles, respectively.

| Tokens and routing | RTX 3080 D / S / M | RTX 4090 D / S / M |
|---|---:|---:|
| 32, balanced | 237.58 / **132.21** / 160.55 | 54.64 / **33.37** / 47.07 |
| 32, skewed | 117.62 / **64.29** / 70.48 | 54.90 / **30.82** / 48.88 |
| 64, balanced | 173.84 / **100.64** / 120.94 | 67.35 / **32.32** / 47.42 |
| 64, skewed | 193.68 / **116.20** / 126.44 | 72.39 / **35.93** / 51.35 |
| 256, balanced | 247.08 / **164.18** / 169.79 | 85.73 / **61.98** / 70.44 |
| 256, skewed | 283.57 / **185.79** / 201.40 | 104.93 / **68.34** / 76.28 |
| 1,024, balanced | 403.38 / 449.71 / **392.79** | 146.02 / 152.90 / **127.77** |
| 1,024, skewed | 466.36 / 444.08 / **388.32** | 157.70 / 156.86 / **132.74** |

[RTX 4090 CSV](moe-cross-gpu.csv) · [RTX 4090 environment](environment.json) · [RTX 3080 CSV](../../rtx3080/cross-gpu/moe-cross-gpu.csv) · [RTX 3080 environment](../../rtx3080/cross-gpu/environment.json)

## Reproduce

Run the harness at source revision `5829980` with the [CUDA 12.6 environment](../../../README.md#reproduce-the-benchmark). Use a distinct output directory on each GPU. The [device telemetry](gpu-telemetry.csv) covers this run and the [subsequent workspace benchmark](../chunked-combine/README.md).

```bash
/path/to/.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --out results/local/cross-gpu
```
