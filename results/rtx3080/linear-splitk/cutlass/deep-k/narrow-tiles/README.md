# Narrow output tiles for Split-K GEMM on RTX 3080

[한국어](README.ko.md)

A narrower output tile creates more output CTAs per K split. This allows a configuration to use fewer splits for similar grid parallelism while storing fewer FP32 partial sums. This study uses the existing Triton Split-K kernel with explicit tile and split settings.

Triton uses M tiles of 16 rows, N tiles of 16 or 32 columns, K tiles of 32 or 64, and 4 to 64 splits. The N=64 controls cover both K tile sizes and 4 to 128 splits. CUTLASS and PyTorch use the same baselines and arithmetic contract as the preceding deep-K comparison. The two additional aligned shapes were included in the same sweep.

## Results

All timings are pooled medians in µs across three processes with different seeds. Each process collected seven batches of 50 CUDA Graph replays per method, with methods shuffled between batches. The wide and narrow columns show the fastest measured fixed Split-K configurations in each family. Workspace counts FP32 partial storage in KiB, excluding operands and output.

| M × N × K | Triton N64/K32 | Triton N64/K64 | Triton N16/32 | CUTLASS | PyTorch µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 64 × 131,072 | 31.27 / 32 | 29.61 / 32 | 29.72 / 16 | 36.23 / 16 | 29.61 |
| 1 × 192 × 65,536 | 41.94 / 96 | 40.37 / 24 | 39.92 / 24 | 46.33 / 24 | 43.85 |
| 4 × 384 × 32,768 | 41.82 / 384 | 40.78 / 96 | 40.10 / 96 | 46.22 / 192 | 42.76 |
| 16 × 1,536 × 16,384 | 78.95 / 768 | 77.23 / 768 | 75.94 / 384 | 80.69 / 768 | 87.90 |
| 16 × 2,048 × 4,096 | 30.84 / 1024 | 29.96 / 512 | 29.61 / 512 | 32.17 / 512 | 40.20 |
| 1 × 128 × 98,304 | 41.14 / 32 | 40.55 / 32 | 40.37 / 32 | 45.28 / 32 | 40.28 |
| 8 × 768 × 24,576 | 59.04 / 384 | 58.04 / 192 | 57.94 / 192 | 62.14 / 384 | 68.57 |

Each cell except PyTorch reports latency / workspace. The best narrow configuration in every row used N32/K64. It was 5.9–18.0% faster than the fastest tested CUTLASS configuration and used the same or less workspace. Compared with the strongest wide Triton K64 configuration, it was 0.2–1.7% faster on six shapes and 0.35% slower on the first. Increasing the K tile from 32 to 64 accounts for most of the latency improvement over the earlier Triton comparison.

At 16 × 1,536 × 16,384, N32/K64 with four splits used 384 KiB and took 75.94 µs. N64/K64 with four splits used the same workspace and took 77.33 µs. The best wide configuration used eight splits, 768 KiB, and 77.23 µs. Both single-row shapes remained within 0.11 µs of PyTorch or faster. These settings are explicitly selected per benchmark shape.


Validation covers FP16 operands and output, FP32 accumulation, comparison against an FP64 reference rounded to FP16, and replay after negating the input. The tolerance was `atol=0.125, rtol=0.002`. All 1,155 recorded combinations passed. The maximum initial absolute error was 0.5. [Previous comparison](../)

## Nsight Systems

On 16 × 1,536 × 16,384, 32 eager calls per method gave median partial and reduction durations of 73.06 and 2.03 µs for N32/K64 with four splits, 73.30 and 2.02 µs for N64/K64 with four splits, and 74.28 and 2.30 µs for N64/K64 with eight splits. The fastest measured CUTLASS method used eight splits, with 78.25 and 2.78 µs kernel medians. Eager tracing was separate from graph replay timing. [Profiles](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, CUDA compiler 12.6.85, CUTLASS v3.8.0, source `7ff98d7`. The native library build uses the previous comparison's command. [Build instructions](../README.md#reproduce)

```bash
for seed in 1 2 3; do
  OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench --deep-k-narrow \
    --library /tmp/cutlass-linear.so --seed "$seed" --out "/tmp/narrow-seed-$seed.csv"
done
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv)
