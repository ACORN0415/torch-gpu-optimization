# Producer warp count for small-M, deep-K Split-K

[한국어](README.ko.md)

Four producer warps gave the lowest pooled median in 13 of 14 shape/dtype combinations on the RTX 3080. The FP16 exception, 3 × 255 × 32,771, had medians of 30.68 µs for two warps and 30.76 µs for four. Two warps led in one of the three process medians. Four warps remain the default. The optional `producer_warps` keyword is available on `linear_splitk` and `prepare_deep_splitk` for explicit experiments.

Within Triton every variant uses the same FP16 or BF16 activation, aligned weight, FP32 workspace, output buffer, 16×32×64 tile and partition count. Only the producer launch width changes. The reducer uses four warps throughout. PyTorch uses the original weight layout and shares the same activation and output. The table gives pooled medians in µs across three seeds and 11 alternating batches of 50 graph replays per seed.

### FP16

| M × N × K | 1 warp | 2 warps | 4 warps | 8 warps | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 × 255 × 32,771 | 35.55 | 30.68 | 30.76 | 31.99 | 35.96 |
| 1 × 191 × 65,539 | 43.03 | 42.47 | 42.23 | 43.62 | 44.95 |
| 5 × 513 × 24,579 | 48.15 | 42.23 | 42.05 | 43.36 | 60.58 |
| 12 × 1,025 × 12,291 | 50.59 | 42.62 | 42.17 | 45.98 | 45.53 |
| 1 × 192 × 65,536 | 40.90 | 40.14 | 40.10 | 40.57 | 43.72 |
| 16 × 1,536 × 16,384 | 77.64 | 77.29 | 76.76 | 76.98 | 88.27 |
| 4 × 384 × 32,768 | 41.00 | 40.73 | 40.49 | 41.02 | 42.58 |

### BF16

| M × N × K | 1 warp | 2 warps | 4 warps | 8 warps | PyTorch |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 × 255 × 32,771 | 35.80 | 30.97 | 30.43 | 32.07 | 46.39 |
| 1 × 191 × 65,539 | 42.82 | 41.70 | 41.65 | 43.36 | 43.44 |
| 5 × 513 × 24,579 | 47.92 | 42.11 | 41.92 | 43.48 | 66.31 |
| 12 × 1,025 × 12,291 | 50.30 | 42.62 | 42.17 | 45.96 | 74.20 |
| 1 × 192 × 65,536 | 40.90 | 40.20 | 40.06 | 40.63 | 43.48 |
| 16 × 1,536 × 16,384 | 78.01 | 81.00 | 76.25 | 77.19 | 96.81 |
| 4 × 384 × 32,768 | 40.90 | 40.43 | 40.24 | 40.69 | 43.81 |

All 210 measured combinations passed an FP64 reference rounded to the output dtype at initialization and after changing the input and replaying the graph. The validation used `atol=0.125`, and `rtol=0.004` for FP16 or `0.008` for BF16. The maximum initial absolute difference was 0.25 for FP16 and 2.0 for BF16 in every method family, including PyTorch. A separate exact integer test checked FP16/BF16 prepared use with new activations, pitched output, optional input copying and both single and multiple splits. The independent review also compiled 24 combinations of tile, dtype and warp count for SM86. [Correctness log](correctness.txt)

## Nsight Systems

On FP16 3 × 255 × 32,771, the producer used 248 CTAs and 10 KiB shared memory per block at every warp count. Increasing threads from 32, 64, 128 to 256 gave 158, 80, 64 and 40 registers per thread, respectively. The producer node medians were 33.04, 27.07, 26.98 and 28.74 µs. Reduction was 2.30 µs in all four captures. These launch resources and separately measured 32-replay traces show how each kernel was launched. [Profile CSVs](profile/) · [Launch resources](profile/launch-resources.csv)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `bab5ffa`.

```bash
for dtype in fp16 bf16; do
  for seed in 1 2 3; do
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_deep_warp_bench --dtype "$dtype" \
      --seed "$seed" --out "$dtype-seed-$seed.csv"
  done
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o producer-profile \
  python -m torch_gpu_optimization.linear.benchmarks.linear_deep_warp_bench --dtype fp16 --case 0 --profile 4
```

FP16 [seed 1](fp16-seed-1.csv), [seed 2](fp16-seed-2.csv), [seed 3](fp16-seed-3.csv) · BF16 [seed 1](bf16-seed-1.csv), [seed 2](bf16-seed-2.csv), [seed 3](bf16-seed-3.csv)
