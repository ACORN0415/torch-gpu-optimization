# Effect of empty-row placement on RTX 3080 SpMM

This benchmark compares randomly dispersed empty rows with a contiguous run of empty rows at the end of the matrix. Both layouts have 65,536 rows, 32,768 columns, 16 entries per active row and the same ordered active CSR column IDs and values for each matched case. The dense RHS is also identical. Only the output row positions and corresponding scheduling metadata change. The workload uses synthetic sparsity.

Three independent processes contributed 42 samples per method, width, fraction and layout. The benchmark alternates which layout runs first between phases, then rotates the methods within each layout. Graph measurements use CUDA events and eager measurements use synchronized wall time. Both reuse plans. Values are pooled medians in µs.

| Width | Empty rows | Layout | Graph natural | Graph fused | Eager natural | Eager fused |
|---|---:|---|---:|---:|---:|---:|
| 64 | 25% | Random | 181.55 | 178.65 | 190.46 | 187.12 |
| 64 | 25% | Tail | 184.62 | 178.09 | 193.70 | 186.11 |
| 64 | 50% | Random | 140.37 | 131.46 | 148.97 | 139.19 |
| 64 | 50% | Tail | 142.12 | 130.18 | 151.38 | 138.57 |
| 64 | 75% | Random | 97.11 | 82.69 | 105.03 | 90.57 |
| 64 | 75% | Tail | 99.54 | 81.96 | 107.69 | 88.92 |
| 128 | 25% | Random | 481.54 | 482.39 | 491.89 | 492.16 |
| 128 | 25% | Tail | 491.43 | 481.74 | 508.64 | 492.39 |
| 128 | 50% | Random | 347.09 | 340.05 | 356.69 | 349.45 |
| 128 | 50% | Tail | 363.14 | 339.97 | 372.76 | 349.12 |
| 128 | 75% | Random | 213.89 | 198.14 | 222.46 | 206.93 |
| 128 | 75% | Tail | 233.47 | 197.55 | 242.14 | 206.14 |

At width 128 and 75% empty rows, natural Graph latency varies from 213.89 to 233.47 µs across layouts, while the fused path stays near 198 µs. Fusion gives 7% and 15% reductions respectively. At 25%, the corresponding Graph change is a 0.2% regression for random and a 2.0% reduction for tail. Placement therefore affects the observed crossover, and the measured shapes do not establish a general threshold.

[Nsight Systems summaries](profile/) cover 32 calls per path at 75% empty and width 128, with one kernel per call. Median natural kernel latency was 212.46 µs for random and 244.22 µs for tail. Median fused kernel latency was 197.80 µs for both to two decimal places. The profiles measure durations and launch counts. All benchmark candidates passed against PyTorch CSR at absolute and relative tolerances of 2e-5, and fused matched the natural result exactly.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench --empty-sweep --empty-layout compare --phase "$phase" \
    --out "results/local/spmm-empty-layout-matched/run-$phase"
done
```
