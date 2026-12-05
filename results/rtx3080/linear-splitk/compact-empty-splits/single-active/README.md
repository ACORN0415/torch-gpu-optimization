# Direct store for a single active Split-K partition

[한국어](README.ko.md)

With `direct_single_split=True`, positive K that fits one K tile can skip scratch and the reduction launch even when the caller requests more than one split. The GEMM writes the output and applies bias, GELU, and residual in the same order as the reducer. It normalizes zero accumulators as the skipped reduction would when adding positive-zero partials. A supplied workspace forces the existing path and remains populated. Shapes requiring more than one K tile keep their selected split schedule.

All variants use the same FP16 tensors, preallocated output, 32×64×32 tiles and row group 4. The directly configured one-split control is listed separately. Nine interleaved batches of 50 CUDA Graph replays run in each of three independently seeded processes. Focused checks include BF16, signed-zero bit patterns, exact and partial K tiles, epilogues, pitched output padding and workspace fallback.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `dee5d99`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --single-sweep --seed "$seed" --out "seed-$seed.csv"
done
for mode in compact single; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode" python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --single-sweep --profile "$mode"
done
```

## Results

CUDA Graph median latency in µs.

| M × N × K | Requested splits | Full | Compact | Direct | One split |
|---|---:|---:|---:|---:|---:|
| 65 × 2049 × 17 | 64 | 103.94 | 10.50 | 9.20 | 8.81 |
| 129 × 1025 × 31 | 16 | 27.14 | 10.59 | 9.40 | 9.40 |
| 129 × 1025 × 32 | 16 | 27.36 | 9.75 | 8.66 | 8.62 |
| 129 × 1025 × 33 | 16 | 27.50 | 10.46 | 9.71 | 9.34 |

At 129×1025×31, Nsight shows a GEMM and reduction in the compact path and one GEMM in the direct path. Logical FP32 scratch falls from 528,900 bytes to zero. The path is opt-in.
