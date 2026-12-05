# Compact FP32 workspace for the last partial GEMM wave

The compact variant stores only the valid output elements from each tail tile. The producer and reducer use the same tile-major offsets over the incomplete first tile row and any following rows. This changes workspace addresses while preserving the output tile geometry, K splits and fixed FP32 reduction. Padded workspace remains the default.

RTX 3080, four-way tail Split-K. Graph medians pool 36 batches per method, dtype and shape across three processes, with 12 calls per batch. Each timing cell shows padded / compact in µs. Logical workspace is the requested FP32 tensor size. Incremental FP16 peak is the PyTorch CUDA allocator measurement with inputs and output preallocated.

| M × N × K | Logical workspace (bytes) | Incremental FP16 peak (bytes) | FP16 Graph | BF16 Graph |
| --- | ---: | ---: | ---: | ---: |
| 1 × 4,353 × 4,099 | 16,384 / 16 | 16,384 / 512 | 125.10 / 125.53 | 125.82 / 125.86 |
| 16 × 4,353 × 4,099 | 16,384 / 256 | 16,384 / 512 | 130.30 / 130.77 | 127.45 / 127.10 |
| 17 × 4,353 × 4,099 | 32,768 / 1,040 | 32,768 / 1,536 | 128.09 / 127.91 | 127.74 / 127.83 |
| 16 × 4,864 × 4,096 | 131,072 / 131,072 | 131,072 / 131,072 | 71.94 / 71.94 | 74.03 / 73.98 |

The 16-byte request incurred 512 bytes of observed incremental allocation. The fully aligned control retained the same workspace in both modes. In these four shapes the Graph medians differed by less than 0.4%. The allocator measurement tracks live PyTorch allocations and excludes CUDA cache reservation.

Nsight Systems captured 32 FP16 eager calls at 16 × 4,353 × 4,099. Each path launched a 72-CTA producer and a one-CTA reduction. The median sum of kernel durations was 131.00 µs padded and 130.94 µs compact. [Profiles](profile/)

Both variants passed the FP64-based reference and CUDA Graph replay checks, including odd dimensions and a tail crossing output tile rows. Maximum absolute errors for compact methods across all tested shapes were 0.001953125 for FP16 and 0.015625 for BF16.

```bash
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_splitk_bench --tail-wave --phase "$phase" \
    --out "results/local/linear-tail-compact/run-$phase"
done
PYTHONPATH=src python results/rtx3080/linear-splitk/tail-wave/compact-workspace/allocation.py
```
