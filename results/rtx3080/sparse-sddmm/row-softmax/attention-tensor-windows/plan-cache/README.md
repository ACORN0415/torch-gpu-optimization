# Persistent hybrid attention plan cache

The cache key hashes the CPU CSR arrays, shape, planning options and format version. The cache stores the resulting CPU tensors and plan metadata in an uncompressed NumPy archive. A payload checksum detects accidental changes and damaged entries are rebuilt. Writes use temporary files and atomic replacement in the same directory. Use an application-owned, trusted cache directory.

The bcsstk17 experiment uses BF16 Q/K/V at width 64, a compact 128-key plan and a four-warp shared grid. The cached and fresh hybrid paths use the same queued upload and the same kernel. Packed SIMT uses the existing blocking upload. The test starts with CPU CSR and resident features and warms both kernels and the cached file before timing. It includes plan preparation, GPU upload and an eager batch, with synchronization after setup and after the last call.

RTX 3080 medians across six process pairs, in milliseconds. All processes use the same cached mask entry. The cache-hit setup includes CSR hashing, NPZ reading, payload validation, tensor reconstruction and GPU upload.

| Calls per plan | Packed SIMT total | Fresh hybrid total | Cached hybrid total | Cached wins vs packed |
| ---: | ---: | ---: | ---: | ---: |
| 64 | 7.54 | 27.97 | 9.22 | 0 / 6 |
| 256 | 26.18 | 44.44 | 26.34 | 4 / 6 |
| 512 | 50.96 | 66.29 | 47.97 | 5 / 6 |
| 2,048 | 199.20 | 202.44 | 181.77 | 6 / 6 |

Across these batch sizes, median cached setup plus upload ranged from 3.21 to 3.47 ms and fresh setup plus upload from 20.95 to 21.89 ms. The cache file occupies 660,824 bytes. A separate cache-miss measurement took 28.74 ms at the median and includes CPU build and file publication, with no GPU upload or explicit durability sync.

Nsight Systems captured 12 preparations per hybrid path. Both performed 72 host-to-device copies totaling 7,884,048 bytes. Summed GPU copy durations were 694.70 µs fresh and 693.63 µs cached. The startup gain comes from CPU-side preparation. [Transfer summaries](profile/)

The cache checks exercised concurrent threaded calls, input and option invalidation, and recovery from a modified array, bad metadata and a truncated file. The benchmark compares restored tensors exactly and checks both GPU outputs against packed SIMT. [Check log](check.log)

```bash
PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/plan-cache/check.py
out=results/local/attention-window-plan-cache-verified
for phase in 1 2 3 4 5 6; do
  PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/plan-cache/bench.py \
    --matrix results/local/spmm-matrices/bcsstk17.tar.gz --cache-dir "$out/cache" \
    --phase "$phase" --out "$out/run-$phase"
done
```
