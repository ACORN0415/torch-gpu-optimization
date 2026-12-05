# Compact row IDs for direct SDDMM on RTX 3080

`make_compact_rows(offsets, edges_per_program=32)` stores one int32 base row per edge tile and one unsigned delta per edge. Deltas use uint8 if possible and uint16 otherwise. If a tile spans more than 65,535 rows, the plan retains ordinary int32 row IDs. The kernel widens the delta before adding the base. The plan preserves CSR order and can be reused while the CSR structure stays fixed.

Each compact path is matched to the direct edge kernel with the same edge tile, warp count, BF16 input, feature width 128, and FP32 output. The three masks are the public matrices and mixed synthetic input from the [SIMT tile sweep](../simt-tiles/). Three processes contributed 24 samples per method and cell. Pooled medians are in µs. Graph uses CUDA events and eager uses synchronized wall time.

| Mask | Edges / warps | Graph direct | Graph compact | Eager direct | Eager compact | Direct row bytes | Compact row bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| cage12 | 8 / 4 | 409.17 | 421.41 | 419.39 | 431.11 | 8,130,144 | 3,048,804 |
| cage12 | 32 / 2 | 290.56 | 286.17 | 300.97 | 297.34 | 8,130,144 | 2,286,604 |
| p2p-Gnutella31 | 8 / 4 | 42.37 | 42.49 | 64.37 | 70.62 | 591,568 | 221,840 |
| p2p-Gnutella31 | 32 / 2 | 42.67 | 41.81 | 66.00 | 68.41 | 591,568 | 166,380 |
| synthetic | 8 / 4 | 12.63 | 13.14 | 61.56 | 65.10 | 122,880 | 46,080 |
| synthetic | 32 / 2 | 12.76 | 13.14 | 61.68 | 64.86 | 122,880 | 34,560 |

The measured plans all used uint8 deltas. With 32 edges per tile, supplemental row storage fell about 72%. In cage12 the packed format uses 2.18 MiB instead of 7.75 MiB. Graph latency was similar to the same-geometry direct control, with about 25 ms median CPU preparation and upload. Gnutella preparation took about 2 ms. Byte counts cover only retained row metadata, excluding CSR columns, CPU scratch and allocator peak. The smaller synthetic mask shows a small eager overhead from the packed path.

BF16 outputs passed against an FP64 reference for each timed case. GPU edge checks cover gaps 255, 256, 32,768, 65,535 and 65,536, empty masks and a partially filled tile. Graph replay with changed features matches the direct output bit for bit for uint8, uint16 and int32 fallback.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --compact-sweep --phase "$phase" \
    --out "results/local/sddmm-compact-rows/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --compact-sweep --matrix "$matrix" --phase "$phase" \
      --out "results/local/sddmm-compact-rows/$matrix-$phase"
  done
done
```

[Nsight Systems](profile/) captured 32 calls per setting on phase 7. At the matched 32-edge/two-warp setting, cage12 medians were 288.29 µs direct and 284.26 µs compact. Gnutella medians were 41.12 and 40.51 µs. Each call launched one GPU kernel. The trace does not measure DRAM bytes. Supplemental metadata can be reduced independently of a small or variable runtime effect.
