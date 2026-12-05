# Key-block reuse in tiled SDDMM on RTX 3080

[한국어](README.ko.md)

[Ziggs (PACT 2026)](https://pact2026.github.io/program/papers/pact26-final141.pdf) identifies reuse opportunities along both mask axes. This experiment measures a column-oriented variant of the existing static Triton SDDMM. A group reuses one key block for up to four query blocks. The kernel swaps the tensor-core dot operands, the dimensions, and any feature permutations together. Its destination lookup transposes the tile coordinates so all paths return scores in the original CSR order. The SIMT edge fallback sees the original operands and ordering. The key orientation is carried by a typed schedule passed via `key_groups`.

The comparison includes independent tiles, pairs and up-to-four query groups, and up-to-four key groups. Each method receives the same mask, feature values and CSR mapping. Stripe workloads are transposes within eight-block slabs, with one active row or column of tiles per slab. The rectangle workloads are transposes within 16-block slabs, with three active rows or columns of tiles per slab. Band and uneven follow the [earlier workloads](../four-tiles/). BF16 inputs use 64 and 128 features, with FP32 scores. Each size and pattern has three independent seeds. Timing is the median across process medians of seven interleaved batches of 50 CUDA Graph replays. CPU schedule build and transfer are outside timing, and the CSV records CPU build time and schedule bytes.

Focused tests compare rectangular, odd-sized operands and independently permuted features to FP64 dot products cast to FP32. Both FP16 and BF16, all group sizes 1/2/4, SIMT tail work and changed-input Graph replay are exercised. RTX 3080, driver 610.88, Nsight Systems 2025.5.2. Source commit `0b458f7`; library versions are in the CSV.

```sh
for size in 1024 4096 8192; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --columns --size "$size" --seed "$seed" \
      --patterns query-stripe key-stripe band uneven query-rectangle key-rectangle --out "$size-$seed.csv"
  done
done
for pattern in key-rectangle query-rectangle; do
  for mode in quad key-quad; do
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
      -o "$pattern-$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --profile "$mode" --profile-pattern "$pattern"
  done
done
```

## Results

CUDA Graph times in µs.

| Size | Pattern | Features | Independent | Query pairs | Query groups | Key groups |
|---|---|---:|---:|---:|---:|---:|
| 1024 | band | 64 | 9.93 | 8.27 | 8.31 | 12.53 |
| 1024 | band | 128 | 9.61 | 9.38 | 9.46 | 12.62 |
| 1024 | key-rectangle | 64 | 8.64 | 8.50 | 8.15 | 9.85 |
| 1024 | key-rectangle | 128 | 8.40 | 8.07 | 8.09 | 9.22 |
| 1024 | key-stripe | 64 | 7.88 | 8.15 | 8.27 | 8.31 |
| 1024 | key-stripe | 128 | 8.42 | 8.42 | 8.19 | 8.40 |
| 1024 | query-rectangle | 64 | 8.56 | 8.52 | 8.46 | 9.63 |
| 1024 | query-rectangle | 128 | 8.35 | 8.77 | 8.52 | 9.77 |
| 1024 | query-stripe | 64 | 8.13 | 8.36 | 8.58 | 8.38 |
| 1024 | query-stripe | 128 | 8.40 | 8.52 | 8.25 | 8.50 |
| 1024 | uneven | 64 | 9.75 | 9.95 | 9.83 | 12.72 |
| 1024 | uneven | 128 | 11.38 | 11.30 | 11.04 | 12.82 |
| 4096 | band | 64 | 15.42 | 12.70 | 11.82 | 28.28 |
| 4096 | band | 128 | 20.79 | 14.66 | 13.11 | 30.82 |
| 4096 | key-rectangle | 64 | 9.56 | 9.69 | 9.65 | 12.31 |
| 4096 | key-rectangle | 128 | 11.57 | 9.95 | 9.83 | 13.37 |
| 4096 | key-stripe | 64 | 8.52 | 8.56 | 8.37 | 9.28 |
| 4096 | key-stripe | 128 | 8.21 | 8.97 | 9.15 | 9.38 |
| 4096 | query-rectangle | 64 | 11.04 | 9.42 | 9.42 | 12.33 |
| 4096 | query-rectangle | 128 | 12.10 | 9.65 | 9.48 | 13.33 |
| 4096 | query-stripe | 64 | 8.23 | 8.42 | 8.31 | 8.29 |
| 4096 | query-stripe | 128 | 8.50 | 8.36 | 8.52 | 9.61 |
| 4096 | uneven | 64 | 16.51 | 14.13 | 13.82 | 24.66 |
| 4096 | uneven | 128 | 21.87 | 17.22 | 17.51 | 28.04 |
| 8192 | band | 64 | 26.64 | 20.60 | 20.13 | 49.25 |
| 8192 | band | 128 | 34.47 | 23.41 | 22.98 | 52.22 |
| 8192 | key-rectangle | 64 | 12.51 | 11.27 | 11.71 | 22.18 |
| 8192 | key-rectangle | 128 | 14.05 | 12.51 | 12.60 | 22.06 |
| 8192 | key-stripe | 64 | 9.93 | 9.85 | 9.89 | 10.32 |
| 8192 | key-stripe | 128 | 9.46 | 10.03 | 10.26 | 10.69 |
| 8192 | query-rectangle | 64 | 12.27 | 9.71 | 9.85 | 17.72 |
| 8192 | query-rectangle | 128 | 14.17 | 12.64 | 12.12 | 20.77 |
| 8192 | query-stripe | 64 | 10.18 | 8.81 | 8.46 | 10.73 |
| 8192 | query-stripe | 128 | 9.61 | 9.44 | 9.79 | 11.63 |
| 8192 | uneven | 64 | 26.72 | 23.67 | 23.92 | 38.44 |
| 8192 | uneven | 128 | 33.59 | 29.29 | 29.55 | 45.28 |

The key-group implementation has no lowest median among the 36 size, pattern, and feature combinations. For the 4096 key-oriented rectangle at feature width 128, key groups use 192 programs against 512 for query groups, yet the Nsight median kernel time is 12.53 µs for key groups and 6.40 µs for query groups. For the query-oriented rectangle, the same times are 11.68 µs and 5.15 µs. Both launch a single kernel in these captures. Launch topology and GPU execution times are measured; the captures do not attribute the cost to any single assembly instruction or memory transaction mechanism. Independent dispatch is still the default.

[Row-major accumulation for key groups](row-major/)
