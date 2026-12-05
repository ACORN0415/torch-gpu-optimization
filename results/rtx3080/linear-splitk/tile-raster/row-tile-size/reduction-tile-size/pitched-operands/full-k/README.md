# Complete K tiles with an isolated masked tail

**English** · [한국어](README.ko.md)

The deterministic Split-K GEMM can use `full_k=True` to read complete K tiles with row and column bounds only. The one partial tile at the end of logical K runs with its K mask in the split that owns it. A split with no tiles writes a zero partial. The split intervals, tile order, FP32 accumulator, and output type remain unchanged. The option changes loop control and can change the generated software pipeline.

The benchmark compares the default and full-K forms on identical physical operands, with original, weight-pitched, and both-pitched layouts. All pitched storage has NaN padding and keeps the same logical K. The benchmark holds four warps, group 4, tile N 64, and the default software pipeline fixed, and uses tile M 32 and 64 for its two shapes. Each process interleaves seven batches of 50 CUDA Graph replays; the sweep has three independently seeded processes. FP64-rounded reference checks and changed-input replay run before timing. Operand storage and reduction workspace do not change between matched variants.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `d493407`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_pitch_bench --full-k-sweep --seed "$seed" --out "seed-$seed.csv"
done
```

For the profiles, run the following command with and without `--profile-full-k`. Use layout `both` with tile 32 and layout `original` with tile 128:

```sh
nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
  -o full python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_pitch_bench --profile both --profile-tile-k 32 --profile-full-k
```

## Results

Median CUDA Graph latency across three processes in µs, shown as masked → full-K.

| M × N × K | Splits | K tile | Original | Pitched weight | Both pitched |
|---|---:|---:|---:|---:|---:|
| 65 × 2049 × 1025 | 1 | 32 | 29.18 → 27.79 | 34.84 → 24.27 | 39.69 → 16.30 |
| 65 × 2049 × 1025 | 1 | 64 | 28.12 → 29.49 | 27.10 → 24.88 | 29.76 → 18.33 |
| 65 × 2049 × 1025 | 1 | 128 | 238.53 → 62.77 | 25.45 → 22.98 | 28.96 → 19.60 |
| 65 × 2049 × 1025 | 4 | 32 | 24.19 → 23.92 | 30.41 → 21.26 | 30.21 → 16.65 |
| 65 × 2049 × 1025 | 4 | 64 | 27.10 → 27.34 | 23.14 → 22.06 | 23.18 → 18.84 |
| 65 × 2049 × 1025 | 4 | 128 | 275.84 → 56.30 | 27.75 → 25.83 | 26.30 → 22.61 |
| 129 × 4096 × 2049 | 1 | 32 | 96.62 → 95.84 | 104.96 → 83.62 | 144.24 → 63.44 |
| 129 × 4096 × 2049 | 1 | 64 | 125.34 → 123.47 | 90.85 → 81.33 | 92.02 → 65.90 |
| 129 × 4096 × 2049 | 1 | 128 | 905.95 → 135.95 | 159.68 → 98.24 | 94.62 → 76.86 |
| 129 × 4096 × 2049 | 4 | 32 | 113.15 → 112.01 | 118.78 → 92.32 | 150.10 → 78.07 |
| 129 × 4096 × 2049 | 4 | 64 | 114.69 → 116.88 | 95.33 → 93.33 | 100.39 → 80.40 |
| 129 × 4096 × 2049 | 4 | 128 | 1072.82 → 127.22 | 175.08 → 105.12 | 101.07 → 105.55 |

For 65×2049×1025 and one split, the both-pitched K-32 Graph median drops from 39.69 to 16.30 µs. Nsight shows 38.79 → 14.53 µs and dynamic shared memory rising from 6 to 12 KiB per program. The same shape's original-stride K-128 kernel drops from 237.53 to 61.64 µs. On 129×4096×2049 with both pitches and K tile 32, Graph replay drops from 144.24 to 63.44 µs. The full-K variant is optional because the comparison shows regressions in some matched configurations.
