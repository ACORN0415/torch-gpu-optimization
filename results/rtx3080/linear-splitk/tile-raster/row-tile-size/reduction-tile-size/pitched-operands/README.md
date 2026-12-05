# Padded physical row strides for odd-K GEMM

**English** · [한국어](README.ko.md)

The standalone Split-K path can read FP16/BF16 views with unit inner stride and a physical row stride at least as large as the logical K. Its matrix bounds, K tile count, split boundaries and reduction storage still use logical K. The benchmark copies identical logical input or weight rows into separately padded backing tensors. Padding is filled with NaNs, the views retain the original logical shape, and no padding value contributes to the results.

The experiment compares four layouts with the same output buffer and GEMM settings: original, input-only pitch, weight-only pitch, and both pitched. Backing row strides round up to a multiple of 128 elements. Measurements reflect both physical alignment and the necessary stride-specific compiler specialization. They do not isolate memory transactions. CSV operand bytes count the two backing tensors required by that layout. Copies, allocations and packing are outside the timed CUDA Graph replays. Tests compare against FP64 rounded to FP16 and validate replay after changing both versions of the input. Focused checks also cover BF16 and nonzero storage offsets.

The sweep uses three separately seeded processes, seven interleaved batches of 50 replays per configuration and a four-row-tile traversal group. The Nsight capture uses 65×2049×1025, split count 1, and tile geometry 32×64×128. RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `1f851d6`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_pitch_bench --seed "$seed" --out "seed-$seed.csv"
done
for layout in original input weight both; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$layout" python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_pitch_bench --profile "$layout"
done
```

## Results

Median CUDA Graph latency across processes in µs.

| M × N × K | Splits | K tile | Original | Input pitched | Weight pitched | Both pitched |
|---|---:|---:|---:|---:|---:|---:|
| 65 × 2049 × 1025 | 1 | 32 | 29.57 | 30.25 | 35.12 | 39.53 |
| 65 × 2049 × 1025 | 1 | 64 | 28.96 | 31.64 | 25.70 | 32.38 |
| 65 × 2049 × 1025 | 1 | 128 | 241.46 | 41.55 | 27.65 | 27.77 |
| 65 × 2049 × 1025 | 4 | 32 | 24.45 | 28.34 | 30.63 | 30.19 |
| 65 × 2049 × 1025 | 4 | 64 | 26.85 | 30.88 | 22.77 | 22.18 |
| 65 × 2049 × 1025 | 4 | 128 | 281.11 | 57.24 | 27.26 | 25.89 |
| 129 × 4096 × 2049 | 1 | 32 | 95.76 | 110.14 | 104.57 | 142.81 |
| 129 × 4096 × 2049 | 1 | 64 | 117.56 | 127.36 | 86.06 | 88.13 |
| 129 × 4096 × 2049 | 1 | 128 | 899.07 | 224.65 | 172.09 | 94.92 |
| 129 × 4096 × 2049 | 4 | 32 | 111.55 | 107.83 | 119.44 | 148.60 |
| 129 × 4096 × 2049 | 4 | 64 | 115.69 | 107.29 | 98.59 | 101.56 |
| 129 × 4096 × 2049 | 4 | 128 | 1073.83 | 237.75 | 177.91 | 100.37 |

At 65×2049×1025 the K-128, one-split graph median drops from 241.46 to 27.65 µs with only the weight pitched. Among all tested configurations for this shape, the best original stride is 24.45 µs and the best pitched configuration is 22.18 µs. For 129×4096×2049 the corresponding best medians are 95.76 and 86.06 µs. Some K-32 layouts regress. The pitched GEMM accepts pre-existing views and performs no implicit packing.

[Complete K tiles with an isolated masked tail](full-k/)

[Weight packing and dynamic activation copy costs](packing-overhead/)

[Direct pitched output between linear layers](direct-output/)
