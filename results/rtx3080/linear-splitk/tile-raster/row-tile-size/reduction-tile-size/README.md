# GEMM reduction tile depth on RTX 3080

**English** · [한국어](README.ko.md)

The deterministic linear kernel accepts K tiles of 32, 64 and 128 elements. The 128 option applies to the standalone linear API; prepared, tail-wave and Stream-K paths retain their previous restrictions. The sweep fixes the row tile at 32 for the 65-row case and 64 otherwise, with 64 output columns, row group 4, four warps, and the default software pipeline. Split-K partial storage remains proportional to the logical output and split count. Different K tiles can change partition boundaries when a dimension is irregular.

The three seeded processes time seven interleaved batches of 50 CUDA Graph launches using the same FP16 input tensors and reused output for each configuration. The benchmark checks each result against FP64 rounded to FP16, then checks replay after changing the input. The PyTorch reference uses its own dispatch. A focused test covers BF16, odd tails and empty split partitions.

Nsight Systems profiles 32 invocations per setting with one split. It compares an aligned 512×4096×4096 shape and the odd 65×2049×1025 shape. CUDA launch metadata is extracted from both captures. RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `9d9afbe`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --k-sweep --seed "$seed" --out "seed-$seed.csv"
done
for k in 32 64 128; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "aligned-k$k" python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --profile 4 --profile-tile-m 64 --profile-tile-k "$k"
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "odd-k$k" python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --profile 4 --profile-tile-m 32 --profile-tile-k "$k" --profile-odd
done
```

## Results

Median CUDA Graph latency across processes in µs.

| M × N × K | Splits | K tile 32 | K tile 64 | K tile 128 | PyTorch |
|---|---:|---:|---:|---:|---:|
| 65 × 2049 × 1025 | 1 | 29.74 | 28.96 | 247.91 | 39.51 |
| 65 × 2049 × 1025 | 4 | 24.66 | 27.28 | 282.75 | 35.72 |
| 129 × 4096 × 2048 | 1 | 60.74 | 61.44 | 73.42 | 77.43 |
| 129 × 4096 × 2048 | 4 | 75.39 | 75.88 | 105.66 | 77.50 |
| 512 × 4096 × 4096 | 1 | 316.95 | 312.75 | 372.06 | 314.27 |
| 512 × 4096 × 4096 | 4 | 362.41 | 367.00 | 469.65 | 310.60 |
| 1024 × 2048 × 1024 | 1 | 80.09 | 81.80 | 106.49 | 79.46 |
| 1024 × 2048 × 1024 | 4 | 142.81 | 141.45 | 212.89 | 80.08 |

K tile 128 is slower than both shorter tiles in all measured medians. For the aligned profile, tile sizes 32, 64 and 128 take 322.04, 321.89 and 384.50 µs, respectively, with 16, 32 and 64 KiB of dynamic shared memory per program. On the odd shape the respective kernel medians are 28.35, 27.73 and 239.74 µs. The resource fields and durations do not identify the cause of the odd-shape slowdown. K tile 32 remains the default.

[Physical row stride at fixed odd K](pitched-operands/)
