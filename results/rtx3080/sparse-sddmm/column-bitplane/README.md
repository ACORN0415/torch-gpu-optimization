# Seventeen-bit column encoding for SDDMM on RTX 3080

`pack_columns_17` stores low uint16 column IDs and one int32 high-bit mask for every 32 edges when the maximum column ID is between 65,536 and 131,071. The kernel interprets the mask as unsigned and extracts the bit for each valid edge. Smaller IDs use the earlier uint8 or uint16 encoding. Larger IDs use int32. The original CSR order and compact row encoding are unchanged.

All comparisons use the same 32-edge, two-warp tile, BF16 features of width 128 and FP32 output. The primary control has the same compact row plan and int32 columns. The other control chooses only an ordinary integer column dtype. Three independent processes contributed 30 samples per method and cell. Graph medians are in µs. Raw CSVs contain eager timings, preparation, column dtype and per-method retained metadata.

| Mask | Direct int32 | Compact rows | Narrow direct columns | 17-bit-capable columns | Encoding used by last column |
|---|---:|---:|---:|---:|---|
| cage12 | 294.53 | 292.99 | 315.61 | 289.53 | uint16 + bitmask |
| p2p-Gnutella31 | 42.92 | 42.07 | 41.34 | 41.38 | uint16 |
| Synthetic | 12.12 | 12.07 | 12.03 | 12.24 | uint16 |

For cage12, column metadata fell from 8,130,144 to 4,319,140 bytes (47%). With compact rows, total index metadata was 6,605,744 bytes versus 16,260,288 bytes for the full int32 edge representation (59% less). Median column preparation including validation, packing and transfer was 3.61 ms. These are retained index sizes. Preparation still uses temporary CPU tensors. Gnutella and the synthetic input fit direct uint16 already.

The two cage12 int32-column controls use the same buffer and GPU specialization. Their timings diverge, which indicates measurement variability. The sweep does not establish a meaningful speedup for the bitmask path. [Nsight Systems](profile/) captured 32 cage12 calls at a separate seed. Both methods launched one kernel per call, with medians of 284.73 µs for int32 columns and 282.85 µs for the bitmask encoding.

All tuned outputs passed against an FP64 reference. GPU tests covered max column IDs 65,535, 65,536, 131,071, and 131,072, both full and partial mask words including bit 31, all four edge tile sizes and exact CUDA Graph replay after changing features. Empty input also passed.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --column-bit-sweep --phase "$phase" \
    --out "results/local/sddmm-column-bitplane/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --column-bit-sweep --matrix "$matrix" --phase "$phase" \
      --out "results/local/sddmm-column-bitplane/$matrix-$phase"
  done
done
```
