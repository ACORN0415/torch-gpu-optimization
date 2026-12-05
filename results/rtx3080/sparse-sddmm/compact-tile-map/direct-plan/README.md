# Direct compact SDDMM plan construction

[한국어](README.ko.md)

`make_hybrid_plan(..., compact_mapping=True)` builds the same representation as making the original CSR tile plan and applying `compact_tile_mapping`. Full tiles with unpermuted columns use row bases without first allocating the 256-entry destination table. For a column permutation, decreasing original column order rules out compression, consecutive increasing original columns qualify, and increasing columns with gaps are checked against actual CSR destinations. Mixed plans write each compressed or explicit tile directly at its final offset. Both builders keep explicit maps where compression would increase resident bytes.

The CPU benchmark measures the complete warmed plan build, including any post-transform, with no device transfer. Each process interleaves seven timed builds per method. Three processes use different seeds. `tracemalloc` separately records a whole-build peak of Python and registered allocator memory, including NumPy allocations. It does not measure process RSS, device memory or total allocation traffic. Plan tensors, their dtypes and contents are checked for equality. Tests also cover ascending column gaps, odd dimensions, permutations, both SIMT tail orders, and CUDA Graph replay with different inputs.

Nsight Systems profiles the same 8192 BF16 band case at feature width 128, with 32 calls and an identical four-tile schedule. It measures GPU equivalence after construction; the CPU timing demonstrates planner latency. RTX 3080, driver 610.88, Nsight Systems 2025.5.2. Source commit `d2c4c65`.

```sh
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --validate
for size in 4096 8192 16384; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for mode in post direct; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --profile "$mode"
done
```

## Results

Medians across three independent process medians.

| Size | Pattern | Post-transform (ms) | Direct (ms) | Post traced peak (MiB) | Direct traced peak (MiB) |
|---|---|---:|---:|---:|---:|
| 4096 | band | 32.99 | 25.81 | 26.57 | 26.57 |
| 4096 | mixed | 27.24 | 18.24 | 19.00 | 19.00 |
| 4096 | partial-tiles | 35.65 | 30.06 | 23.25 | 23.25 |
| 4096 | reversed-band | 36.82 | 35.14 | 28.58 | 28.58 |
| 8192 | band | 51.12 | 41.92 | 53.13 | 53.13 |
| 8192 | mixed | 40.50 | 29.58 | 38.24 | 38.24 |
| 8192 | partial-tiles | 53.28 | 44.87 | 46.50 | 46.50 |
| 8192 | reversed-band | 62.20 | 61.07 | 57.16 | 57.16 |
| 16384 | band | 96.55 | 78.76 | 106.25 | 106.25 |
| 16384 | mixed | 70.57 | 56.98 | 76.74 | 76.74 |
| 16384 | partial-tiles | 92.70 | 78.37 | 93.00 | 93.00 |
| 16384 | reversed-band | 122.20 | 117.63 | 114.32 | 114.32 |

At size 16384, direct construction reduces the band and mixed build medians by about 18% and 19%, respectively. It removes the transient dense table for fully compressible maps while both builders still create the full edge-grouping workspace. Whole-build tracked peaks are essentially equal in this sweep, as are resident plan bytes. The post-transform and direct Nsight kernel medians are 18.08 and 18.27 µs, respectively. The direct option is explicit and both GPU paths receive byte-for-byte identical tensors.

[Bounded histogram tile grouping](bucketed/)
