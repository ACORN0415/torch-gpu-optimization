# Balanced contiguous Split-K partitions

[한국어](README.ko.md)

`balanced_splits=True` divides the logical K tiles into contiguous ranges whose lengths differ by at most one. If there are B tiles and S requested splits, the first B mod S partitions get one extra tile. Combined with `compact_splits=True`, it executes min(B,S) nonempty splits with positive K. The original ceil-chunk policy can use fewer active splits. Both reducers use the requested width; balanced partitions can change FP32 accumulation grouping across splits.

The sweep compares the original full grid, the original partition scheme without empty splits, and balanced partitions without empty splits. All variants use matched FP16 inputs, output reuse, a 32×64×32 tile and group four. CUDA Graph timing uses nine interleaved batches of 50 replays in three processes. Balanced outputs are checked against FP64 rounded to FP16, and each replay is checked against its own eager result after changing the input. Focused tests also cover FP16/BF16, empty reductions, caller-owned workspace and fused epilogues.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `abae291`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --balanced-sweep --seed "$seed" --out "seed-$seed.csv"
done
for mode in compact balanced; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode" python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --profile "$mode" --profile-uneven
done
```

## Results

Graph latency in µs, medians across three processes.

| M × N × K | Splits | Original | Compact ceil-chunk | Compact balanced | Active ceil → balanced |
|---|---:|---:|---:|---:|---:|
| 65 × 2049 × 65 | 64 | 105.70 | 12.37 | 12.10 | 3 → 3 |
| 65 × 129 × 513 | 16 | 9.83 | 9.83 | 10.10 | 9 → 16 |
| 129 × 1025 × 257 | 16 | 29.51 | 17.08 | 17.14 | 9 → 9 |
| 129 × 1025 × 960 | 8 | 17.39 | 17.31 | 17.14 | 8 → 8 |
| 129 × 1025 × 2048 | 64 | 111.96 | 112.05 | 112.84 | 64 → 64 |
| 129 × 1025 × 2049 | 64 | 123.54 | 76.29 | 119.52 | 33 → 64 |

For the last shape, balanced scratch grows from 17,453,700 to 33,849,600 bytes. Nsight median kernel times are 46.60 → 67.01 µs for the GEMM and 29.19 → 53.21 µs for the reducer. Balanced distribution stays opt-in.
