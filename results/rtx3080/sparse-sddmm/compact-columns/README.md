# Compact column IDs for direct SDDMM on RTX 3080

`compact_columns(cols, column_count)` validates CPU int32 column IDs and selects uint8 for maximum IDs up to 255 or uint16 for IDs up to 65,535. Larger IDs fall back to contiguous int32. `sampled_dot_compact` accepts all three column dtypes and widens them before addressing features. Output stays FP32 in original CSR order.

The primary control is the same 32-edge, two-warp kernel using the same compact row plan and int32 columns. A direct edge control retains both row and column IDs as int32. The inputs use BF16 features of width 128, and the three fixed masks come from the [SIMT study](../simt-tiles/). Three processes contributed 24 samples for each method and clock. The table reports pooled Graph medians in µs and logical retained bytes for row plus column metadata. The benchmark retains both representations for comparison, so the byte counts do not describe total process VRAM or allocator peak.

| Matrix | Column dtype selected | Graph direct | Graph compact rows | Graph compact rows and cols | Direct index bytes | Compact rows index bytes | Compact rows and cols bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| cage12 | int32 | 294.49 | 290.30 | 290.00 | 16,260,288 | 10,416,748 | 10,416,748 |
| p2p-Gnutella31 | uint16 | 43.09 | 42.07 | 41.30 | 1,183,136 | 757,948 | 462,164 |
| synthetic | uint16 | 12.03 | 13.73 | 12.33 | 245,760 | 157,440 | 96,000 |

Gnutella's total index metadata fell 61% against the direct representation and 39% against compact rows with int32 columns. Column validation, conversion and upload took a median of about 0.21 ms. Cage12 kept int32 columns and reused the int32 GPU buffer; its two compact methods execute the same kernel specialization. Eager timings are in the raw CSVs because the additional column compression did not consistently change wall time.

All timed output values passed against an FP64 sampled-dot reference. GPU boundary checks covered column IDs 255, 256, 32,768, 65,535 and 65,536. Each replay after modifying the feature tensor matched the int32 control bit for bit. Empty columns and rejection of invalid IDs were also verified.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --column-sweep --phase "$phase" \
    --out "results/local/sddmm-compact-cols/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --column-sweep --matrix "$matrix" --phase "$phase" \
      --out "results/local/sddmm-compact-cols/$matrix-$phase"
  done
done
```

[Nsight Systems](profile/) captured 32 BF16 invocations on Gnutella per setting at a separate seed. Both methods launched one kernel per call. The median was 40.32 µs with int32 columns and 39.90 µs with uint16 columns. The capture measures kernel latency and launch counts. It does not measure DRAM traffic.
