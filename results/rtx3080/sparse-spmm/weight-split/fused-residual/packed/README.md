# Packed FP16 residual entries on RTX 3080

[한국어](README.ko.md)

The alternative residual layout stores each unsigned 16-bit column in the low half of a 32-bit word and the original FP16 value bits in the high half. Triton loads one word per entry, masks and shifts to recover the fields, and bitcasts the value back to FP16 before the existing FP32 accumulation. The separate-array comparator has the same four logical bytes per entry and shares the same int32 row offsets. The original CSR tensors are treated as immutable. Time and temporary allocations to build the representation are outside this benchmark.

The packed and separate layouts use the same cuSPARSELt product, read the same residual support and use identical tile configurations within each comparison. Both execute two kernels. The [parent tile study](../tiles/) defines the width-dependent candidate settings. We compared two tiles per workload, at 1024², 3072² and 4096², with RHS widths 8, 32, 64 and 128. Each shape was run in separate processes with seeds 1, 2 and 3. Within each process CUDA Graph replay batches are interleaved and timing excludes preparation. The CSVs log the seven batch measurements per graph. The benchmark asserts zero difference between the two layouts, both eager and with mutated RHS under Graph replay, and validates against FP64 rounded to FP16. A separate focused test exercises the uint16 upper boundary and negative weights, empty rows, odd channel tails, strided tensors and replay. Independent review checked all 65,536 FP16 bit patterns with four representative column indices on CPU.

Source commit `76267c1`. RTX 3080, driver 610.88 and Nsight Systems 2025.5.2. PyTorch, Triton and the structured backend are recorded in the CSVs.

```sh
python -m torch_gpu_optimization.sparse.weights.checks.sparse_weight_residual_test
for size in 1024 3072 4096; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --confirm --compare-packing --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none -o separate \
  python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-tile 8 64 2
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none -o packed \
  python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-tile 8 64 2 --profile-packed
```

## Results

Medians across three independent processes, in µs.

| Size | RHS | Tile | Separate | Packed | Seeds faster |
|---|---:|---|---:|---:|---:|
| 1024² | 8 | (16, 8, 4) | 22.10 | 21.73 | 3/3 |
| 1024² | 8 | (32, 8, 4) | 21.83 | 21.34 | 2/3 |
| 1024² | 32 | (16, 32, 2) | 21.52 | 22.16 | 0/3 |
| 1024² | 32 | (16, 32, 4) | 21.95 | 22.08 | 1/3 |
| 1024² | 64 | (8, 64, 2) | 22.96 | 22.88 | 2/3 |
| 1024² | 64 | (16, 32, 4) | 24.72 | 24.74 | 1/3 |
| 1024² | 128 | (8, 64, 2) | 27.18 | 27.40 | 2/3 |
| 1024² | 128 | (16, 32, 4) | 31.48 | 30.45 | 3/3 |
| 3072² | 8 | (16, 8, 4) | 57.16 | 53.96 | 3/3 |
| 3072² | 8 | (32, 8, 4) | 51.30 | 49.78 | 3/3 |
| 3072² | 32 | (16, 32, 2) | 61.85 | 61.58 | 3/3 |
| 3072² | 32 | (16, 32, 4) | 64.61 | 63.77 | 3/3 |
| 3072² | 64 | (8, 64, 2) | 73.97 | 73.77 | 2/3 |
| 3072² | 64 | (16, 32, 4) | 84.93 | 83.64 | 3/3 |
| 3072² | 128 | (8, 64, 2) | 121.47 | 121.46 | 1/3 |
| 3072² | 128 | (16, 32, 4) | 136.74 | 135.23 | 3/3 |
| 4096² | 8 | (16, 8, 4) | 80.98 | 75.30 | 3/3 |
| 4096² | 8 | (32, 8, 4) | 69.82 | 66.97 | 3/3 |
| 4096² | 32 | (16, 32, 2) | 84.75 | 84.32 | 2/3 |
| 4096² | 32 | (16, 32, 4) | 90.17 | 87.92 | 3/3 |
| 4096² | 64 | (8, 64, 2) | 120.38 | 120.87 | 1/3 |
| 4096² | 64 | (16, 32, 4) | 139.96 | 137.50 | 3/3 |
| 4096² | 128 | (8, 64, 2) | 205.97 | 205.95 | 2/3 |
| 4096² | 128 | (16, 32, 4) | 237.24 | 233.94 | 2/3 |

The strongest repeatable result is 4096² RHS 8 at tile (16, 8, 4), with total graph time down 7.0%. Nsight Systems at that shape shows residual-kernel median 35.65 → 29.84 µs over 32 calls, while the cuSPARSELt kernel stays near 46 µs. The RHS-8 captures use the same commands above with `--profile-width 8 --profile-tile 16 32 4` replacing the tile option. At RHS 128 and tile (8, 64, 2), residual medians are 161.64 and 160.83 µs and total graph time is effectively unchanged. At 1024² RHS 32 and tile (16, 32, 2), packing is slower in every seed. The separate arrays remain the default.

[The residual column compression study](../column-delta/README.md) measures two exact layouts with smaller metadata and slower Graph execution.
