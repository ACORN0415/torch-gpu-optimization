# Software pipeline depth for linear GEMM on RTX 3080

**English** · [한국어](README.ko.md)

The optional `stages` parameter controls Triton's software pipeline depth for the GEMM kernel. It is omitted by default, which selects three stages with the tested NVIDIA backend. The reduction kernel and its workspace are independent of this choice.

Each shape and split count uses fixed tile sizes and traversal. The 65-row case uses a 32×64×32 tile and the other shapes use 64×64×32, each with a four-row-tile group and four warps. The benchmark compares FP16 inputs against PyTorch with a reused output. Results are medians across three independent seeded processes, each timing seven interleaved batches of 50 CUDA Graph replays. All overrides match the default bit-for-bit on the same inputs. The sweep tests changed-input replay and compares results to FP64 rounded to FP16. The focused test also covers BF16 and odd or empty operands.

The RTX 3080 profile uses 512×4096×4096 with one split and the same 64-row tile as the sweep. CUDA launch resource counts are extracted from Nsight Systems. These data measure kernel durations and launch resources. Source commit `e2d9cb6`. Driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --stage-sweep --seed "$seed" --out "seed-$seed.csv"
done
for stage in 1 2 3 5; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "stage-$stage" python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --profile 4 --profile-tile-m 64 --profile-stages "$stage"
done
```

## Results

Median CUDA Graph latency across processes in µs. Default and explicit stage 3 are controls with the same effective setting.

| M × N × K | Splits | Default | Stage 1 | Stage 2 | Stage 3 | Stage 4 | Stage 5 | PyTorch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 65 × 2049 × 1025 | 1 | 30.33 | 29.78 | 29.63 | 29.59 | 29.63 | 29.63 | 39.61 |
| 65 × 2049 × 1025 | 4 | 26.79 | 26.58 | 26.69 | 26.73 | 26.75 | 27.03 | 39.53 |
| 129 × 4096 × 2048 | 1 | 62.12 | 69.32 | 69.34 | 62.36 | 63.98 | 63.00 | 79.07 |
| 129 × 4096 × 2048 | 4 | 76.70 | 83.13 | 78.30 | 76.84 | 77.84 | 78.13 | 79.15 |
| 512 × 4096 × 4096 | 1 | 322.29 | 362.58 | 341.52 | 326.14 | 327.23 | 326.25 | 320.92 |
| 512 × 4096 × 4096 | 4 | 380.09 | 392.85 | 380.68 | 376.89 | 381.32 | 386.52 | 320.84 |
| 1024 × 2048 × 1024 | 1 | 82.66 | 88.64 | 86.71 | 82.66 | 83.17 | 83.87 | 82.08 |
| 1024 × 2048 × 1024 | 4 | 145.35 | 147.52 | 149.85 | 146.43 | 146.43 | 149.24 | 82.37 |

On the profiled shape, the median kernel time is 356.83 µs at stage 1, 336.94 µs at stage 2, 322.11 µs at stage 3, and 323.46 µs at stage 5. Stage 5 doubles dynamic shared memory from 16 to 32 KiB per program compared to stage 3, with 96 registers per thread in both. The sweep does not establish a broadly better depth. The backend default remains active unless explicitly overridden.
