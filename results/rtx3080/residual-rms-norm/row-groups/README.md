# Multiple rows per residual RMSNorm program on RTX 3080

`prepare_residual_rms_norm(..., rows_per_program=2)` optionally schedules two or four rows in each program. With four warps fixed, this can reduce launch grid size for short rows. The row and feature masks are independent, and normalization reduces only across features. The fused residual and normalization share compute helpers with the one-row path. All schedules retain the same two output tensors and Granite rounding boundaries.

Three processes contributed 36 samples per method and cell. CUDA Graph medians below are in µs. Each case uses the exact same inputs across methods. Eager timing and all PyTorch controls are included in the raw CSVs.

| Dtype | Rows × Width | PyTorch compiled | 1 row | 2 rows | 4 rows |
|---|---:|---:|---:|---:|---:|
| bfloat16 | 1 × 2048 | 10.97 | 11.30 | 10.28 | 10.15 |
| bfloat16 | 3 × 73 | 9.77 | 8.83 | 8.19 | 9.39 |
| bfloat16 | 16 × 4096 | 12.71 | 12.97 | 15.83 | 17.49 |
| bfloat16 | 128 × 4096 | 14.12 | 11.35 | 11.26 | 12.97 |
| bfloat16 | 512 × 73 | 13.01 | 11.35 | 10.75 | 12.97 |
| bfloat16 | 512 × 2048 | 16.77 | 16.13 | 16.26 | 16.13 |
| bfloat16 | 2048 × 256 | 14.89 | 13.39 | 14.88 | 17.28 |
| float16 | 1 × 2048 | 10.28 | 10.71 | 11.35 | 9.94 |
| float16 | 3 × 73 | 10.11 | 11.22 | 10.24 | 11.27 |
| float16 | 16 × 4096 | 10.07 | 10.20 | 11.65 | 11.73 |
| float16 | 128 × 4096 | 11.34 | 10.93 | 10.20 | 11.35 |
| float16 | 512 × 73 | 9.64 | 10.37 | 9.63 | 9.26 |
| float16 | 512 × 2048 | 17.45 | 16.00 | 16.30 | 15.83 |
| float16 | 2048 × 256 | 14.04 | 15.49 | 14.21 | 13.95 |

At 512 × 73, the FP16 four-row and BF16 two-row paths reduced pooled Graph latency by 10.7% and 5.3% respectively. Their per-process Graph medians improved in all three processes. On 16 × 4096, grouping regressed for both dtypes. The default remains one row per program.

Residual sums passed bitwise comparison against PyTorch across all cases. Norm outputs passed the reported tolerance. Replay checks for all group sizes cover three rows of width 73, changed input and weight, and poisoned outputs. They also test four-row tiles at width 8192. The refactored single-row path passed the Granite compatibility check.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.normalization.benchmarks.residual_rms_norm_bench --phase "$phase" --out "results/local/residual-rms-row-groups/run-$phase"
done
```

[Nsight Systems](profile/) recorded 32 eager calls per setting at 512 × 73, with one CUDA kernel per call. Median FP16 kernel time fell from 2.05 to 1.89 µs with four rows, and BF16 fell from 2.02 to 1.89 µs with two rows. The Nsight captures used a fresh phase-7 seed. They validate the kernel-time direction independently of the interleaved Graph timing.
