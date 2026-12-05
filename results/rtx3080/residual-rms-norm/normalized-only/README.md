# Output-only residual RMSNorm on RTX 3080

`prepare_residual_rms_norm(..., return_combined=False)` returns only the normalized tensor. The residual sum is still rounded to the input dtype before normalization, with its values kept in the program and no separate global store. The existing API returns both outputs by default. Use the normalized-only option when no downstream operation needs the residual sum.

The matched Triton control executes the same one-row, four-warp tile, writes both buffers and discards the residual result after the call. PyTorch eager and static full-graph compiled controls return only the normalized result. The compiler is configured to preserve low-precision rounding. PyTorch out uses an in-place add into a low-precision staging buffer and a separate normalized output.

Three processes contributed 30 samples per method and case. Medians are in µs. Graph uses CUDA events and eager uses synchronized wall time. Preparation and compilation are excluded.

| Dtype | Rows × Width | Clock | PyTorch compiled | Triton writes both | Triton normalized only |
|---|---:|---|---:|---:|---:|
| bfloat16 | 1 × 2048 | eager-wall | 94.24 | 29.75 | 26.92 |
| bfloat16 | 1 × 2048 | graph-gpu | 9.69 | 9.56 | 9.60 |
| bfloat16 | 16 × 4096 | eager-wall | 92.70 | 30.77 | 28.51 |
| bfloat16 | 16 × 4096 | graph-gpu | 11.14 | 12.21 | 10.97 |
| bfloat16 | 512 × 2048 | eager-wall | 94.72 | 34.35 | 30.16 |
| bfloat16 | 512 × 2048 | graph-gpu | 19.11 | 15.44 | 13.99 |
| bfloat16 | 2048 × 4096 | eager-wall | 107.09 | 108.95 | 81.63 |
| bfloat16 | 2048 × 4096 | graph-gpu | 82.18 | 101.55 | 76.42 |
| float16 | 1 × 2048 | eager-wall | 94.54 | 29.91 | 27.23 |
| float16 | 1 × 2048 | graph-gpu | 10.28 | 9.26 | 11.86 |
| float16 | 16 × 4096 | eager-wall | 98.66 | 32.47 | 29.58 |
| float16 | 16 × 4096 | graph-gpu | 9.76 | 10.24 | 10.15 |
| float16 | 512 × 2048 | eager-wall | 101.92 | 35.10 | 31.25 |
| float16 | 512 × 2048 | graph-gpu | 16.72 | 16.90 | 16.68 |
| float16 | 2048 × 4096 | eager-wall | 112.06 | 108.26 | 80.73 |
| float16 | 2048 × 4096 | graph-gpu | 81.15 | 100.99 | 75.90 |

The normalized results passed the eager-reference checks. The API rejects a residual output buffer when normalization-only is selected and rejects output aliases. Replay checks cover identical normalized bit patterns with and without the extra store for rows-per-program values 1, 2 and 4 on an odd shape. The original Granite check also passed.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.normalization.benchmarks.residual_rms_norm_bench --normalized-only --phase "$phase" \
    --out "results/local/rms-norm-only/run-$phase"
done
```

At 2048 × 4096, Graph latency fell about 25% versus Triton writing both outputs. At 1 × 2048 there was no Graph improvement. The [allocator check](allocator-check.log) measured 32 MiB of additional allocated CUDA tensor memory for a two-output binding and 16 MiB for a normalized-only binding on the same 2048 × 4096 inputs. This measurement excludes pre-existing input memory and does not measure peak memory or DRAM transactions.

[Nsight Systems](profile/) recorded 32 FP16 invocations per path at 2048 × 4096. Each invocation launched one kernel. Median GPU durations were 98.00 µs for Triton writing both, 73.46 µs for Triton normalized only and 80.58 µs for compiled PyTorch normalized only. A follow-up commit adds the replay assertions without changing the measured kernels.
