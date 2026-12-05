# Low-precision direct CSR SDDMM on RTX 3080

The existing CSR-offset paths now accept contiguous FP16 and BF16 features and return FP32 sampled dots. Operands are converted to FP32 before multiplying. Both CSR kernels load the left feature once per row or segment. The row-based schedule needs only CSR offsets and columns. The segmented schedule adds one pair of int32 values per segment of up to 16 edges and skips empty rows. The direct edge baseline uses an int32 row ID for each edge. Both direct edge settings and all CSR variants see the same edge order, BF16 operands of width 128 and FP32 output contract.

Three processes contributed 48 samples per method and clock. Medians are in µs. Graph uses GPU events and eager uses synchronized wall time. The table shows the best Graph setting within each CSR family for each input, with eager timing for that same candidate. The raw CSVs contain two edge and six CSR settings.

| Matrix | Schedule | Graph | Eager | Supplemental metadata |
|---|---|---:|---:|---:|
| cage12 | edge | 404.69 | 415.06 | 8,130,144 B |
| cage12 | edge32-w2 | 287.15 | 298.32 | 8,130,144 B |
| cage12 | csr-row-w2 | 348.16 | 356.42 | 0 B |
| cage12 | csr-plan-w1 | 395.99 | 403.61 | 1,462,560 B |
| p2p-Gnutella31 | edge | 42.41 | 61.97 | 591,568 B |
| p2p-Gnutella31 | edge32-w2 | 42.67 | 62.94 | 591,568 B |
| p2p-Gnutella31 | csr-row-w2 | 61.01 | 67.83 | 0 B |
| p2p-Gnutella31 | csr-plan-w1 | 44.63 | 61.68 | 133,336 B |
| synthetic | edge | 12.49 | 59.02 | 122,880 B |
| synthetic | edge32-w2 | 12.12 | 58.26 | 122,880 B |
| synthetic | csr-row-w1 | 14.29 | 57.64 | 0 B |
| synthetic | csr-plan-w1 | 13.70 | 58.10 | 32,768 B |

Metadata sizes exclude the common input CSR offsets, column IDs, features and outputs. For cage12, the row schedule eliminates 7.75 MiB of supplemental row IDs, at roughly 21% higher Graph latency than the tuned direct edge kernel. Relative to the default eight-edge kernel it is 14% faster in Graph replay. For p2p-Gnutella31, the one-warp segment plan saves about 77% of supplemental storage versus direct edges and increases Graph latency about 5%. Its preparation and upload took a median of about 30 ms. The zero plan time reported for direct edge modes excludes the shared harness's row-ID creation. These results leave the default path unchanged.

All timed outputs passed against FP64 sampled dots. Separate checks cover FP16, BF16 and FP32, empty and repeated CSR offsets, row lengths at and above the segment boundary, partial feature tiles, FP32 outputs and Graph replay with updated features. The existing FP32 caller contract remains unchanged.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --csr-sweep --phase "$phase" \
    --out "results/local/sddmm-csr-bf16/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --csr-sweep --matrix "$matrix" --phase "$phase" \
      --out "results/local/sddmm-csr-bf16/$matrix-$phase"
  done
done
```

[Nsight Systems](profile/) captured 32 calls per configuration on phase 7. On cage12 the tuned edge and row kernel medians were 288.40 and 355.34 µs. On p2p-Gnutella31 the direct edge and segmented kernel medians were 41.38 and 43.60 µs. Every configuration launched one CUDA kernel per call. The trace measures kernel timing and launch count, rather than DRAM traffic or allocation.
