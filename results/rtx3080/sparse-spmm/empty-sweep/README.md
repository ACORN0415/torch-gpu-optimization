# Fused SpMM across empty-row fractions on RTX 3080

The synthetic CSR matrix has 65,536 rows, 32,768 columns and 16 entries per active row. Each phase uses one random ordering to select nested sets of empty rows. Surviving rows keep their original columns and values, and each output width uses the same dense RHS across fractions within a phase. Overall nnz falls as the empty-row fraction rises. All methods share inputs in each case, and the natural and fused Triton paths use the same 16-entry tile and two warps for active rows.

Three independent processes contributed 42 samples per method and cell. Pooled medians are in µs. Graph replay uses CUDA events. Eager includes synchronized wall time. Both reuse prebuilt plans. The 0% case runs the unfused active-row kernel on the fused API path because the fill has no work.

| Output width | Empty rows | Graph natural | Graph fused | Eager natural | Eager fused |
|---|---:|---:|---:|---:|---:|
| 64 | 0% | 221.78 | 222.85 | 230.74 | 231.56 |
| 64 | 25% | 182.01 | 178.86 | 191.04 | 187.53 |
| 64 | 50% | 140.89 | 131.54 | 149.93 | 139.64 |
| 64 | 75% | 97.15 | 82.47 | 104.54 | 91.30 |
| 64 | 90% | 64.34 | 52.99 | 73.18 | 68.95 |
| 128 | 0% | 617.13 | 624.08 | 628.33 | 634.29 |
| 128 | 25% | 481.36 | 482.65 | 491.95 | 492.72 |
| 128 | 50% | 347.77 | 340.48 | 358.00 | 349.60 |
| 128 | 75% | 214.02 | 198.91 | 223.00 | 207.03 |
| 128 | 90% | 135.33 | 113.96 | 143.89 | 121.86 |

The largest Graph savings occur at 90% empty rows. At 25%, the small changes vary by output width. The measured fractions apply to this device and randomly distributed empty rows. They do not establish a general dispatch threshold. All timed methods passed against PyTorch CSR at absolute and relative tolerances of 2e-5, and the fused output matched the natural Triton output exactly.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench --empty-sweep --phase "$phase" \
    --out "results/local/spmm-empty-sweep/run-$phase"
done
```

[Nsight Systems profiles](profile/) at width 128 recorded 32 invocations and one CUDA kernel per invocation for both paths. At 25% empty rows, median kernel durations were 480.56 µs natural and 481.17 µs fused. At 90% they were 148.14 µs natural and 112.23 µs fused. These are separate eager captures, while the Graph numbers above come from an interleaved benchmark.
