# Row-major accumulators for key-grouped SDDMM on RTX 3080

[한국어](README.ko.md)

The key groups retain one key block while loading up to four query blocks. This variant changes the tensor-core accumulator to the original query-by-key orientation. In the four-tile case it computes a 64×16 result instead of the transposed 16×64 result. The final mapping lookup follows the query/key axes, and output stays in the original CSR order. The transpose-oriented comparator and row-major variant use the same group records, features, boundaries, and tail kernel. The benchmark measures all changes in lowering and output address layout together.

The [parent workloads](../) are used unchanged. The sweep covers 1024², 4096² and 8192² masks with BF16 feature widths 64 and 128. Each shape runs in three separate processes. Values are medians across process medians, with seven interleaved batches of 50 CUDA Graph replays per process. Scheduling and representative setup are outside timed replay. The CSVs include independent, pair, and query-group controls. Prepared schedule size and result storage are equal between the two key variants.

Both paths are checked against FP64 sampled dots rounded to FP32. Focused tests use FP16 and BF16, odd rectangular dimensions and feature widths, independent feature permutations, 1/2/4-tile branches, SIMT tails and changed-input Graph replay. Source commit `3da0a06`. RTX 3080, driver 610.88, Nsight Systems 2025.5.2; library versions are recorded in the CSVs.

```sh
for size in 1024 4096 8192; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --columns --size "$size" --seed "$seed" \
      --patterns query-stripe key-stripe band uneven query-rectangle key-rectangle --out "$size-$seed.csv"
  done
done
for pattern in key-rectangle band; do
  for mode in quad key-quad key-row-major; do
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
      -o "$pattern-$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --profile "$mode" --profile-pattern "$pattern"
  done
done
```

## Results

CUDA Graph times in µs.

| Size | Pattern | Features | Independent | Query pairs | Query groups | Transposed key groups | Row-major key groups |
|---|---|---:|---:|---:|---:|---:|---:|
| 1024 | band | 64 | 9.85 | 8.29 | 8.35 | 12.51 | 8.64 |
| 1024 | band | 128 | 9.91 | 9.73 | 9.61 | 13.00 | 9.56 |
| 1024 | key-rectangle | 64 | 8.25 | 8.54 | 8.50 | 9.93 | 8.38 |
| 1024 | key-rectangle | 128 | 8.74 | 8.44 | 8.52 | 9.75 | 9.20 |
| 1024 | key-stripe | 64 | 8.03 | 8.07 | 8.38 | 8.52 | 8.21 |
| 1024 | key-stripe | 128 | 8.21 | 8.31 | 8.46 | 8.74 | 8.25 |
| 1024 | query-rectangle | 64 | 8.46 | 8.64 | 8.50 | 9.77 | 8.62 |
| 1024 | query-rectangle | 128 | 8.38 | 8.79 | 8.46 | 9.85 | 8.48 |
| 1024 | query-stripe | 64 | 8.13 | 8.27 | 8.62 | 8.11 | 8.33 |
| 1024 | query-stripe | 128 | 8.48 | 8.27 | 8.68 | 8.36 | 8.58 |
| 1024 | uneven | 64 | 9.73 | 9.79 | 9.46 | 12.68 | 9.65 |
| 1024 | uneven | 128 | 11.65 | 10.96 | 11.55 | 12.66 | 11.34 |
| 4096 | band | 64 | 15.32 | 12.37 | 12.29 | 28.14 | 11.51 |
| 4096 | band | 128 | 20.77 | 14.64 | 13.27 | 30.88 | 13.21 |
| 4096 | key-rectangle | 64 | 9.89 | 9.85 | 9.67 | 12.78 | 8.87 |
| 4096 | key-rectangle | 128 | 11.24 | 9.52 | 10.08 | 13.74 | 9.63 |
| 4096 | key-stripe | 64 | 8.85 | 8.52 | 8.62 | 9.48 | 8.62 |
| 4096 | key-stripe | 128 | 8.50 | 9.28 | 9.20 | 9.52 | 8.46 |
| 4096 | query-rectangle | 64 | 10.08 | 9.93 | 8.95 | 12.43 | 9.63 |
| 4096 | query-rectangle | 128 | 11.12 | 9.52 | 9.67 | 12.96 | 9.83 |
| 4096 | query-stripe | 64 | 8.50 | 8.27 | 8.25 | 8.42 | 8.19 |
| 4096 | query-stripe | 128 | 8.34 | 8.23 | 8.60 | 9.34 | 9.30 |
| 4096 | uneven | 64 | 15.99 | 14.05 | 13.60 | 23.96 | 13.95 |
| 4096 | uneven | 128 | 21.69 | 17.10 | 17.65 | 27.26 | 17.41 |
| 8192 | band | 64 | 26.85 | 20.81 | 20.11 | 49.46 | 19.39 |
| 8192 | band | 128 | 33.34 | 23.12 | 22.73 | 50.63 | 22.77 |
| 8192 | key-rectangle | 64 | 12.68 | 11.94 | 11.53 | 21.44 | 9.69 |
| 8192 | key-rectangle | 128 | 14.32 | 13.03 | 12.82 | 22.22 | 12.64 |
| 8192 | key-stripe | 64 | 9.42 | 9.58 | 9.75 | 10.50 | 8.62 |
| 8192 | key-stripe | 128 | 9.58 | 10.20 | 10.06 | 10.94 | 9.73 |
| 8192 | query-rectangle | 64 | 12.57 | 10.59 | 9.58 | 19.91 | 12.43 |
| 8192 | query-rectangle | 128 | 14.23 | 12.39 | 12.45 | 21.57 | 12.65 |
| 8192 | query-stripe | 64 | 9.87 | 8.42 | 8.29 | 10.61 | 9.91 |
| 8192 | query-stripe | 128 | 9.36 | 9.54 | 9.46 | 11.90 | 10.69 |
| 8192 | uneven | 64 | 28.57 | 25.25 | 24.94 | 41.76 | 24.78 |
| 8192 | uneven | 128 | 35.10 | 30.21 | 30.25 | 47.25 | 30.64 |

Row-major key groups improve on transposed key groups in 34 of 36 median comparisons and in all three seeds for 32 comparisons. They have the lowest median of the five measured methods in 11 comparisons. For 4096 and 128 features on the key-oriented rectangle, the medians are 13.74 → 9.63 µs versus transposed key groups and 10.08 µs for query groups. The same key grouping uses 192 programs in either layout. The Nsight kernel medians are 12.48 → 5.15 µs and 6.43 µs for query groups. On the band mask the corresponding key kernel medians are 29.96 → 11.36 µs and 11.49 µs for query groups. The captures record launch resources and timing, and do not measure individual memory transactions. Row-major key grouping is explicitly selectable; existing dispatch is unchanged.
