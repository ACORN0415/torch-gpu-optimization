# Group-128 INT8 tile sweep and weight-scale layout

Three independent processes benchmarked nine tile and warp configurations plus one group-major weight-scale layout for the existing baseline tile. Each configuration occupies each position once in the ten cyclic orders per process. The pooled medians in µs include online activation quantization and BF16 output. All candidates matched their original-layout reference output bitwise at each shape.

| M | Baseline BM × BN, warps | Baseline layout | Group-major layout, same tile |
|---|---|---:|---:|
| 1 | 16 × 64, 4 | 39.94 | 42.15 |
| 16 | 16 × 64, 4 | 41.47 | 43.99 |
| 128 | 64 × 64, 4 | 85.67 | 112.30 |
| 512 | 64 × 128, 4 | 612.65 | 503.08 |

The first three cases use N=K=4608. M=512 uses N=13824 and K=4608. The previous default configurations remained fastest among the tested unmodified layouts. At the largest shape, making the group index the outer dimension of resident weight scales reduced Graph latency by 17.9%. Nsight Systems measured 586.88 → 466.34 µs for the GEMM kernel and 24.19 → 24.03 µs for quantization across 32 calls per path. Group-major layout preserves the resident scale byte count. Conversion is offline and was outside timing.

Small shapes favored the original row-major weight scales. The layout option is explicit and the default is unchanged. The benchmark tests only the baseline tile with group-major scales.

Run a phase with `.venv/bin/python -m torch_gpu_optimization.linear.benchmarks.linear_int8_block_tune --phase 1 --out results/local/linear-int8-tune/run-1`. The captured driver was 610.88.
