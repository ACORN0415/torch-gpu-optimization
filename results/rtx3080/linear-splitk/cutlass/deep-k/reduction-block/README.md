# Split-K reduction block size for small outputs

[한국어](README.ko.md)

On the RTX 3080, reducing the number of output elements per CTA improved Split-K for small outputs with many K partitions. For BF16 1 × 191 × 65,539 with 64 requested splits, switching from 256 to 16 reduced graph replay from 42.12 to 40.41 µs. Larger outputs can favor the current 256-element default. `linear_splitk` and `prepare_deep_splitk` accept an explicit `reduction_block` of 16, 32, 64, 128 or 256.

```python
from torch_gpu_optimization.linear.linear_splitk import prepare_deep_splitk

run = prepare_deep_splitk(activation, weight, splits=64, reduction_block=16)
output = run()
```

All Triton candidates use the same input, aligned weight, output, split count, 16×32×64 producer tile, four producer warps, four reducer warps and FP32 workspace allocation. Only the number of output elements handled by each reduction CTA changes. PyTorch in the raw CSVs reads the original weight layout. The values below are pooled medians from 33 batches of 50 CUDA Graph replays across three independent seeded processes.

| M × N × K | Splits | Reduction block | FP16 default → selected µs | BF16 default → selected µs |
| --- | ---: | ---: | ---: | ---: |
| 1 × 191 × 65,539 | 64 | 16 | 41.39 → 40.26 | 42.12 → 40.41 |
| 3 × 255 × 32,771 | 32 | 32 | 30.27 → 29.66 | 30.35 → 29.74 |
| 16 × 4,096 × 4,096 | 4 | 16 | 56.05 → 57.79 | 56.38 → 58.28 |

## Additional input shapes

Before the additional measurements, we selected a rule using the requested split count and logical output size. It uses 16 elements for at most 256 outputs with at least 64 splits, otherwise 32 for at most 1,024 outputs with at least 32 splits, and 256 for the remaining cases. This comparison uses the rule to select an explicit option. Existing callers continue to receive 256 by default.

| M × N × K | Splits | Selected block | FP16 default → selected µs | BF16 default → selected µs |
| --- | ---: | ---: | ---: | ---: |
| 1 × 128 × 98,304 | 64 | 16 | 41.02 → 40.47 | 40.80 → 40.32 |
| 1 × 63 × 131,075 | 128 | 16 | 30.04 → 29.04 | 29.45 → 29.04 |
| 2 × 257 × 49,155 | 32 | 32 | 42.09 → 41.51 | 42.00 → 41.39 |
| 1 × 512 × 49,152 | 32 | 32 | 77.97 → 77.72 | 77.84 → 77.70 |
| 7 × 640 × 28,675 | 8 | 256 | 63.12 → 63.12 | 63.28 → 63.28 |

All eight changed shape/dtype cases improved their pooled median by 0.18–3.34%. The selected size beat 256 in 23 of 24 process medians and ranked first among the measured options in four of eight changed pooled cases. The initial group also had cases in which the smallest block lost in individual processes.

All 540 timed combinations passed the rounded FP64 reference and changed-input replay checks. Initial errors reached 0.25 in FP16 and 2.0 in BF16, under `atol=0.125`, `rtol=0.004` and `0.008` respectively. The reduction block may change the FP32 summation order. Separate FP16/BF16 checks verify all five block sizes with non-power-of-two active splits, pitched outputs, fused bias/GELU/residual and prepared-plan replay. [Correctness log](correctness.txt)

## Nsight Systems

With BF16 1 × 191 × 65,539, the reduction grid expanded from one to 12 CTAs and its node median fell from 2.85 to 1.63 µs. Reported registers per thread fell from 96 to 40. For FP16 3 × 255 × 32,771, switching from 256 to 32 used 24 instead of three CTAs and lowered the reducer median from 2.30 to 1.60 µs. On FP16 16 × 4,096 × 4,096, using 16 launched 4,096 instead of 256 reduction CTAs and increased the reducer time from 2.27 to 4.74 µs. Each trace captured 32 isolated graph replays. [Profiles](profile/) · [Launch resources](profile/launch-resources.csv)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `13f90b1`.

```bash
for dtype in fp16 bf16; do
  for seed in 1 2 3; do
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_deep_warp_bench --reduction-sweep --dtype "$dtype" \
      --seed "$seed" --out "$dtype-seed-$seed.csv"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_deep_warp_bench --reduction-sweep --reduction-holdout \
      --dtype "$dtype" --seed "$seed" --out "$dtype-holdout-$seed.csv"
  done
done
PYTHONPATH=src python results/rtx3080/linear-splitk/cutlass/deep-k/reduction-block/check_prepared.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o reducer-profile \
  python -m torch_gpu_optimization.linear.benchmarks.linear_deep_warp_bench --dtype bf16 --case 1 --profile-reduction 16
```

FP16 [first sweep](fp16-seed-1.csv) · [additional shapes](fp16-holdout-1.csv)

BF16 [first sweep](bf16-seed-1.csv) · [additional shapes](bf16-holdout-1.csv)
