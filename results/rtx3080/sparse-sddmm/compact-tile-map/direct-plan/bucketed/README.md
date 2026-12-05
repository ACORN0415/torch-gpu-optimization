# Bounded histogram grouping for compact SDDMM plans

[한국어](README.ko.md)

`make_hybrid_plan(..., compact_mapping=True, bucket_tiles=True)` can count tiles by their encoded ID with a CPU histogram. The bounded path is used only when the full tile grid has no more positions than the CSR has entries. Larger grids use the sorted grouping. A minimum reduction records the first CSR position per tile. The dense tile list is sorted by that position, and a stable sort preserves order within each SIMT tail tile. The no-dense-tiles fast path retains the original CSR order. The finished plan, including all destination maps, matches the sorted planner.

The benchmark compares CPU construction with direct compact maps in both cases. Three processes with different seeds each time seven interleaved plan builds per method. Timed runs exclude device upload. Python and NumPy tracked allocation peaks are collected in separate runs with `tracemalloc`. These peaks exclude process RSS, device allocations and untracked allocator memory. All timed bucket fixtures meet the tile-grid bound. Focused checks cover a sparse sorted fallback, a bounded all-tail input, both tail orders, permutations, partial tiles and changed-input CUDA Graph replay.

AMD Ryzen 5 5600, Python 3.10.12, NumPy 2.2.6, PyTorch 2.14.1+cu126. GPU verification uses RTX 3080, driver 610.88, and Nsight Systems 2025.5.2. Source commit `be3112c`.

```sh
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --validate
for size in 4096 8192 16384; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --grouping --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for mode in sort bucket; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_plan_bench --profile "$mode"
done
```

## Results

Medians across three independently seeded processes.

| Size | Pattern | Sort (ms) | Bucket (ms) | Sort tracked peak (MiB) | Bucket tracked peak (MiB) |
|---|---|---:|---:|---:|---:|
| 4096 | band | 25.76 | 19.76 | 26.57 | 17.03 |
| 4096 | mixed | 22.76 | 15.35 | 19.00 | 11.51 |
| 4096 | partial-tiles | 29.96 | 21.10 | 23.25 | 15.03 |
| 4096 | reversed-band | 32.98 | 21.95 | 28.58 | 19.05 |
| 8192 | band | 42.35 | 30.84 | 53.13 | 36.06 |
| 8192 | mixed | 34.96 | 29.22 | 38.24 | 25.03 |
| 8192 | partial-tiles | 44.09 | 36.66 | 46.50 | 32.06 |
| 8192 | reversed-band | 58.26 | 37.25 | 57.16 | 40.10 |
| 16384 | band | 77.22 | 58.89 | 106.25 | 80.13 |
| 16384 | mixed | 60.31 | 52.18 | 76.74 | 58.07 |
| 16384 | partial-tiles | 79.50 | 62.29 | 93.00 | 72.13 |
| 16384 | reversed-band | 115.43 | 75.04 | 114.32 | 88.19 |

At size 16384, the band mask shows 77.22 → 58.89 ms build time and 106.25 → 80.13 MiB tracked peak. The bucket planner produces identical device metadata. At 8192 and feature width 128, both GPU profiles launch the same single kernel, with 18.40 µs and 18.37 µs median times for sort and bucket plans. This change targets the CPU setup phase. Bucket grouping remains opt-in.
