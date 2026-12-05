# Output tile traversal for FP16 linear GEMM

**English** · [한국어](README.ko.md)

[HyTiS](https://doi.org/10.1145/3712285.3759771) motivates cache-local GEMM scheduling. [From Roofline to Ruggedness](https://arxiv.org/abs/2605.29752v2) examines shape-sensitive GEMM performance on Intel Battlemage. This RTX 3080 experiment isolates row-tile grouping in the existing Triton linear kernel. Group sizes 1, 2, 4, and 8 visit the same output tiles, with the shorter final group handled separately in the tile-index arithmetic. The group size of one retains the original traversal. Tile dimensions are fixed at 16×64×32. Split counts are 1 and 4, with the same deterministic reducer and workspace size for a given split count.

The benchmark compares the grouped kernels and PyTorch CUDA matrix multiplication with the same FP16 inputs and reused output allocation. PyTorch does not receive the custom split count and appears as a reference in both comparison sets. CUDA Graph timing uses seven interleaved rounds of 50 replays. The graph captures workspace allocation for split-K outside timed replays. Exact parity against the original traversal is checked before and after changing the input in place; reference comparison uses FP64 outputs rounded to FP16.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Nsight Systems 2025.5.2. Source commit `6e60d50`.

```sh
for seed in 1 2 3; do python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --seed "$seed" --out "seed-$seed.csv"; done
for group in 1 4 8; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "g$group" python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --profile "$group"
done
```

## Results

CUDA Graph latency in µs. Medians across three processes.

| M × N × K | Splits | Group 1 | Group 2 | Group 4 | Group 8 | PyTorch |
|---|---:|---:|---:|---:|---:|---:|
| 65 × 2049 × 1025 | 1 | 30.64 | 31.48 | 31.48 | 31.50 | 39.61 |
| 65 × 2049 × 1025 | 4 | 30.23 | 30.97 | 31.07 | 30.99 | 39.49 |
| 129 × 4096 × 2048 | 1 | 90.48 | 100.64 | 92.18 | 87.00 | 80.75 |
| 129 × 4096 × 2048 | 4 | 106.13 | 107.54 | 107.07 | 105.66 | 82.15 |
| 512 × 4096 × 4096 | 1 | 1141.29 | 811.21 | 677.11 | 674.53 | 321.50 |
| 512 × 4096 × 4096 | 4 | 938.82 | 747.23 | 722.31 | 733.16 | 321.45 |
| 1024 × 2048 × 1024 | 1 | 163.31 | 166.73 | 167.71 | 167.92 | 81.22 |
| 1024 × 2048 × 1024 | 4 | 232.78 | 239.62 | 237.36 | 237.45 | 82.60 |

At 512 × 4096 × 4096 and one split, Nsight median kernel times are 1167.27 µs, 672.11 µs, and 662.82 µs for group sizes 1, 4, and 8 respectively. Each capture has one kernel per call. The profile measures latency, with no memory transactions collected. Other shapes show mixed results, so grouped traversal is opt-in.

[Output row tile size sweep](row-tile-size/)
