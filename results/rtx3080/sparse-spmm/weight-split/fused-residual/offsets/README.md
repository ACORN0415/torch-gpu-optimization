# Guarded 32-bit offsets for fused residual SpMM

[한국어](README.ko.md)

This variant computes the element offsets of dense RHS and output tiles in signed 32-bit arithmetic before adding them to the device pointers. It uses Python integers to prove that strides and the last possible tile address fit, including channels masked in the tail. It falls back to the original 64-bit addressing if either operand requires it. CSR entry offsets remain 64-bit in both variants. The prepared weight representation and output size are identical.

We compare the complete split path, consisting of the same cuSPARSELt product and the same residual tile, with separate FP16 values and uint16 columns. The sweep uses the default and confirmation tile configurations from the [tile study](../tiles/), square 1024² and 4096² weights, RHS widths 8, 32, 64 and 128, and three independent processes. Times are medians across process medians from seven randomized rounds of 50 CUDA Graph replays. The profiler checks that operands fit the requested narrow path before capture. Both paths use two kernels per call. Graph timings exclude Python dispatch and the range check.

The layouts and address widths match exactly in eager and changed-input Graph replay. Focused tests cover the signed-32-bit offset boundary using meta tensors, plus a real CUDA singleton-dimension view with an oversized stride to test the 64-bit fallback without a large allocation.

RTX 3080, driver 610.88, Nsight Systems 2025.5.2. PyTorch and Triton versions and the structured backend are recorded in the CSVs. Source commit `163a767`.

```sh
python -m torch_gpu_optimization.sparse.weights.checks.sparse_weight_residual_test
for size in 1024 4096; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --confirm --compare-offsets --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for width in 32 128; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none -o "wide-$width" \
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-width "$width" --profile-tile 8 64 2
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none -o "narrow-$width" \
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune --profile-width "$width" --profile-tile 8 64 2 --profile-narrow
done
```

## Results

Medians across three independent processes, in µs.

| Size | RHS | Tile | 64-bit | 32-bit | Seeds faster |
|---|---:|---|---:|---:|---:|
| 1024² | 8 | (16, 8, 4) | 22.12 | 21.79 | 2/3 |
| 1024² | 8 | (32, 8, 4) | 21.20 | 21.38 | 2/3 |
| 1024² | 32 | (16, 32, 2) | 21.61 | 22.18 | 1/3 |
| 1024² | 32 | (16, 32, 4) | 21.98 | 21.98 | 2/3 |
| 1024² | 64 | (8, 64, 2) | 22.90 | 22.86 | 2/3 |
| 1024² | 64 | (16, 32, 4) | 25.25 | 25.17 | 1/3 |
| 1024² | 128 | (8, 64, 2) | 26.78 | 26.19 | 1/3 |
| 1024² | 128 | (16, 32, 4) | 30.54 | 30.64 | 0/3 |
| 4096² | 8 | (16, 8, 4) | 81.06 | 81.22 | 0/3 |
| 4096² | 8 | (32, 8, 4) | 69.82 | 69.88 | 1/3 |
| 4096² | 32 | (16, 32, 2) | 84.97 | 84.99 | 1/3 |
| 4096² | 32 | (16, 32, 4) | 89.97 | 90.19 | 1/3 |
| 4096² | 64 | (8, 64, 2) | 122.29 | 122.43 | 1/3 |
| 4096² | 64 | (16, 32, 4) | 141.00 | 140.88 | 2/3 |
| 4096² | 128 | (8, 64, 2) | 212.75 | 211.97 | 2/3 |
| 4096² | 128 | (16, 32, 4) | 240.44 | 242.57 | 2/3 |

No shape and tile combination is faster in all three seeds. Across the 16 comparisons the median change ranges from 2.21% lower latency to 2.65% higher latency. At 4096², Nsight records residual medians of 46.97 → 47.59 µs at RHS 32 and 161.56 → 162.25 µs at RHS 128 with the profiled tile. The guard and narrow specialization remain available for experiments. The standard path continues to use 64-bit offsets.
