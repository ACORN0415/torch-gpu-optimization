# RHS and K tile tuning for the fused residual

[한국어](README.ko.md)

Each graph executes the same prepared cuSPARSELt product and fused residual with unsigned 16-bit columns. Tiles are recorded as (entries per K tile, RHS channels per tile, warps). Widths below the configured RHS tile use the effective width shown in the CSV. Duplicate effective combinations are removed.

We screened the 4096² seed-1 matrix and confirmed the selected candidates on seeds 2 and 3 at 1024², 3072² and 4096². Timings are CUDA event medians of seven randomized rounds of 50 replays per graph, after 10 warmup replays. The table takes the median of the two independent confirmation runs. Matrices have independent retention probability 0.5. We checked each candidate against the rounded FP64 reference, then updated the captured RHS in place and checked replay outputs, including dense. Focused checks also cover odd-width tails and strided buffers.

| Weight | RHS width | Default fused (µs) | Candidate fused (µs) | Dense (µs) |
|---|---:|---:|---:|---:|
| 1024² | 8 | 22.13 | 21.65 | 9.71 |
| 1024² | 32 | 21.60 | 21.56 | 9.35 |
| 1024² | 64 | 25.02 | 22.87 | 12.51 |
| 1024² | 128 | 31.45 | 27.63 | 15.42 |
| 3072² | 8 | 57.29 | 51.34 | 32.09 |
| 3072² | 32 | 64.78 | 62.04 | 35.91 |
| 3072² | 64 | 87.54 | 76.44 | 87.40 |
| 3072² | 128 | 134.77 | 122.57 | 87.65 |
| 4096² | 8 | 80.93 | 70.99 | 59.10 |
| 4096² | 32 | 95.51 | 90.35 | 58.45 |
| 4096² | 64 | 138.94 | 122.11 | 58.61 |
| 4096² | 128 | 235.09 | 204.45 | 156.53 |

For RHS 128 the (8, 64, 2) candidate wins all six confirmation runs against the default. At 3072² and RHS 64 it also wins both runs against dense. Dense wins the other 11 shape-width comparisons by median. The default is retained and the measured candidates are explicitly selectable. Tile choice does not change prepared weights or output storage.

At 4096² and RHS 128, Nsight Systems reports median residual kernel time of 193.56 → 162.06 µs while the cuSPARSELt kernel stays near 49.8 µs. Both launch two kernels per call.

RTX 3080, driver 610.88, Nsight Systems 2025.5.2. PyTorch and Triton versions and the sparse backend are recorded in each CSV. Source commit `302a932`.

```sh
python -m torch_gpu_optimization.sparse.weights.checks.sparse_weight_residual_test
python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --out 4096-1.csv
for size in 1024 3072 4096; do
  for seed in 2 3; do
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --confirm --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop -o default \
  python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-tile 16 32 4
nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop -o tuned \
  python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-tile 8 64 2
```
