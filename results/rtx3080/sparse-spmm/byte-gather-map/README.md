# Row-relative byte maps for Tensor Core SpMM

A tile with at most 64 distinct columns has at most 64 entries in any of its sorted, distinct CSR rows. The compact map encodes local edge indices 0–63 and the missing-entry sentinel −1 with signed bytes. The Tensor Core branch reads the CSR row start to reconstruct each edge address. The wider map stores absolute int32 edge positions. Both use identical row groups, neighbor IDs, values and output positions.

RTX 3080, FP16 inputs and FP32 output, width 64. Graph event and synchronized eager medians pool 48 batches per method and clock from three processes, each averaging 12 calls. Plan build and upload are excluded from timing. Logical plan sizes describe each plan in isolation.

Each latency cell shows absolute map → byte map in µs.

| Mask | Tiled windows | Logical plan bytes | CUDA Graph | Eager |
| --- | ---: | ---: | ---: | ---: |
| bcsstk17 | 1,404 | 6,207,964 → 1,894,876 | 27.39 → 22.27 | 67.40 → 66.64 |
| ca-GrQc | 24 | 209,712 → 135,984 | 62.29 → 62.38 | 72.39 → 72.70 |
| cage12 | 3 | 534,028 → 524,812 | 429.82 → 435.41 | 437.33 → 441.77 |

The bcsstk17 plan shrank by 69.5% and its Graph median by 18.7%. The Graph gain held in all three processes. Median build and upload stayed near 175 ms. The two lower-coverage masks saved metadata, with similar or higher Graph latency.

Decoded byte maps matched absolute indices exactly, including missing entries and the maximum offset of 63. FP16 and BF16 CUDA Graph replay with changed inputs passed at width 67, with a partial tile and empty row. The replay compares floating-point outputs within tolerance. The compressed path's largest absolute error against PyTorch CSR across the benchmark was 1.14e-5.

Nsight Systems captured 32 bcsstk17 Graph replays per path. Each used one kernel. Median durations were 23.06 µs for the absolute map and 18.15 µs for the byte map. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  for matrix in bcsstk17.tar.gz ca-GrQc.txt.gz cage12.tar.gz; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --matrix "results/local/spmm-matrices/$matrix" \
      --phase "$phase" --out "results/local/spmm-map-byte/$matrix-$phase"
  done
done
```
