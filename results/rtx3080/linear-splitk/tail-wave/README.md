# Split-K restricted to the last partial output wave

The RTX 3080 advertises 68 SMs. This experiment uses that count to define a logical wave of output tiles. The mixed producer computes complete waves without splitting K. Only output tiles in the last partial wave use K splits. A second kernel reduces those partials in fixed order. All Triton controls share the same 16 × 64 output tile, K tile 32, and FP32 accumulation. The schedule is a static experiment motivated by [Stream-K's discussion of wave quantization](https://arxiv.org/abs/2301.03598); it uses no persistent work assignment. Recent [FACT experiments](https://arxiv.org/html/2604.26666v1) also compare scheduling strategies across GEMM geometries.

RTX 3080 Graph latency medians in µs from 27 batches per dtype, shape and method across three processes. Each batch averages 12 calls. Each latency cell gives FP16 / BF16. Scratch is explicitly allocated FP32 workspace and excludes the result, allocator pools and PyTorch internals.

| M × N × K | Output tiles | PyTorch | No split | Full 4-way | Tail 4-way | Scratch, full / tail (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 × 2,176 × 4,096 | 34 | 45.14 / 40.11 | 45.31 / 42.07 | 33.96 / 33.19 | 33.71 / 32.94 | 557,056 / 557,056 |
| 16 × 4,352 × 4,096 | 68 | 61.53 / 60.67 | 67.58 / 67.07 | 59.73 / 60.16 | 67.75 / 70.31 | 1,114,112 / 0 |
| 16 × 4,353 × 4,099 | 69 | 65.45 / 129.88 | 124.76 / 125.95 | 106.07 / 105.73 | 138.91 / 138.49 | 1,114,368 / 16,384 |
| 16 × 4,864 × 4,096 | 76 | 89.26 / 89.09 | 72.36 / 72.19 | 66.21 / 66.30 | 74.49 / 74.07 | 1,245,184 / 131,072 |
| 16 × 5,888 × 4,096 | 92 | 91.73 / 91.73 | 83.87 / 83.63 | 79.27 / 79.36 | 86.78 / 87.04 | 1,507,328 / 393,216 |
| 17 × 4,353 × 4,099 | 138 | 70.83 / 102.57 | 125.27 / 125.53 | 119.89 / 119.79 | 126.12 / 126.29 | 1,184,016 / 32,768 |

All tiles are split at 34 tiles. At exactly 68 tiles the tail path dispatches the unsplit kernel and allocates no workspace. For nonzero tails after a complete wave, 4-way tail scratch fell 73.9–98.5% versus full 4-way splitting, but Graph latency rose at each tested shape. With only tail tiles, padding the final rows or columns can make its workspace larger than full splitting. The default linear and split-K paths remain unchanged.

Nsight Systems captured 32 eager FP16 calls at 76 output tiles. The unsplit kernel launched 76 CTAs and took 70.25 µs at the median. Full 4-way splitting launched 304 producer and 304 reduction CTAs, totaling a median 66.06 µs of GPU kernel time. Tail splitting launched 100 producer and eight reduction CTAs, totaling 72.59 µs. [Kernel summaries](profile/)

All tested outputs passed checks against the FP64 product rounded to FP16 or BF16. The largest absolute errors for the tail methods were 0.001953125 and 0.015625 respectively. Replay checks covered odd output dimensions, incomplete K blocks, more splits than populated K chunks, zero K, zero M and a supplied output tensor.

```bash
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_splitk_bench --tail-wave --phase "$phase" \
    --out "results/local/linear-tail-wave/run-$phase"
done
```

[Compact workspace without tail tile padding](compact-workspace/)
