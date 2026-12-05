# CSR SpMM row tile sweep on RTX 3080

The row path now exposes the number of CSR entries per loop iteration and the number of warps per program. The default remains eight entries and four warps. The sweep compared five candidates with the default, PyTorch CSR, and the two existing segmentation variants. Each of three processes per shape used identical FP32 inputs across methods and rotated methods through every position. Each median uses 27 samples. Uniform rows have 16 entries. Skewed rows include empty rows, rows with eight entries, and rows with 512 entries.

Representative medians in µs, with CUDA events on a captured graph or synchronized wall time in eager mode.

| Matrix | Pattern | Width | Graph default | Graph 16 entries, 2 warps | Graph hybrid | Eager PyTorch CSR | Eager 16 entries, 2 warps |
|---|---|---:|---:|---:|---:|---:|---:|
| 1024² | Uniform | 64 | 11.43 | 10.75 | 12.03 | 49.00 | 55.05 |
| 1024² | Skewed | 64 | 16.47 | 21.24 | 13.31 | 48.32 | 54.84 |
| 4096² | Uniform | 64 | 16.38 | 15.45 | 19.03 | 61.58 | 56.39 |
| 4096² | Skewed | 64 | 25.77 | 25.69 | 22.78 | 48.60 | 55.63 |
| 8192² | Uniform | 128 | 45.74 | 40.87 | 57.94 | 76.05 | 57.74 |
| 8192² | Skewed | 128 | 62.89 | 62.55 | 68.61 | 80.51 | 69.14 |

The 16-entry, two-warp candidate reduced Graph latency by 3–11% across the uniform cases. Skewed inputs showed a regression of up to 29% against the row default. The [Nsight Systems summaries](profile/) for uniform 4096² width 64 recorded one kernel per call across 32 calls for each setting. Median kernel duration moved from 12.45 to 11.26 µs. These traces establish launch count and duration.

All timed methods passed against PyTorch CSR at absolute and relative tolerances of 0.0002. A separate validation covered empty rows and width 73 for each candidate. The timing runs span two source commits recorded in the environment JSON. The second commit adds argument validation, edge coverage and profiling selection while preserving the measured launch configurations.

```sh
for dimension in 1024 4096 8192; do
  for phase in 1 2 3; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_bench --sweep-row-tiles --dimension "$dimension" --phase "$phase" \
      --out "results/local/spmm-row-tiles/$dimension-$phase"
  done
done
```
