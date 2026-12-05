# Warp and row grouping sweep for residual RMSNorm on RTX 3080

The prepared residual RMSNorm now exposes `num_warps` values 1, 2, and 4. The sweep crosses those values with 1, 2, and 4 rows per CUDA program. Inputs, rounding, outputs and reusable storage are identical. CUDA Graph medians use GPU events. Eager measurements use synchronized wall time. Three processes contributed 72 samples per cell, and the CSVs include all methods.

The table compares the default 1 row / 4 warps, the best four-warp choice and the best overall choice for Graph replay on the same sweep. Values are in µs. Tile selections reflect observed medians rather than a dispatch policy.

| Dtype | Rows × Width | Default | Best 4-warp time | Best rows / warps | Best time |
|---|---:|---:|---:|---|---:|
| bfloat16 | 1 × 2048 | 9.89 | 8.79 | 2 / 4 | 8.79 |
| bfloat16 | 3 × 73 | 9.46 | 8.57 | 1 / 1 | 8.02 |
| bfloat16 | 16 × 4096 | 10.84 | 9.56 | 2 / 4 | 9.56 |
| bfloat16 | 128 × 4096 | 11.14 | 9.09 | 2 / 4 | 9.09 |
| bfloat16 | 512 × 73 | 9.65 | 9.00 | 4 / 1 | 8.19 |
| bfloat16 | 512 × 2048 | 16.90 | 16.16 | 2 / 2 | 16.09 |
| bfloat16 | 2048 × 256 | 11.48 | 11.19 | 1 / 2 | 10.28 |
| float16 | 1 × 2048 | 9.56 | 9.47 | 4 / 2 | 9.47 |
| float16 | 3 × 73 | 9.99 | 9.34 | 2 / 2 | 8.96 |
| float16 | 16 × 4096 | 13.40 | 13.40 | 1 / 4 | 13.40 |
| float16 | 128 × 4096 | 10.92 | 10.92 | 1 / 2 | 10.71 |
| float16 | 512 × 73 | 10.28 | 8.23 | 4 / 4 | 8.23 |
| float16 | 512 × 2048 | 17.28 | 16.55 | 4 / 4 | 16.55 |
| float16 | 2048 × 256 | 13.23 | 12.20 | 4 / 1 | 11.90 |

For 2048 × 256, the two-row, one-warp candidate improved Graph latency against the default in all three processes for both dtypes. Against the equally grouped four-warp control it improved all three FP16 processes, and one of three BF16 processes. At 16 × 4096, the pooled medians favored four warps for both dtypes. The measured crossover depends on shape and dtype.

All timed residual sums matched PyTorch bit for bit and normalization passed the tolerance in the harness. Further replay checks validated one- and two-warp four-row groups at odd width 73 and maximal width 8192, with a partial last group, changed inputs and poisoned outputs.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.normalization.benchmarks.residual_rms_norm_bench --warp-sweep --phase "$phase" \
    --out "results/local/rms-warp-sweep/run-$phase"
done
```

At 2048 × 256, FP16 pooled Graph medians were 13.23 µs for one row/four warps, 13.99 µs for two rows/four warps and 11.99 µs for two rows/one warp. At the same BF16 shape they were 11.48, 11.19 and 11.22 µs respectively.

[Nsight Systems](profile/) recorded 32 one-kernel FP16 calls per setting at that shape, with kernel medians of 4.16, 4.19 and 3.46 µs respectively. The two grouped configurations each launched 1024 CTAs. Moving from four to one warp reduced threads per CTA from 128 to 32 and increased registers per thread from 22 to 48. Neither recorded local memory per thread in this capture. The traces do not measure SM occupancy or cache hit rates.
