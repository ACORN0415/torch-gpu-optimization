# Producer pipeline depth for small-M, deep-K Split-K

[한국어](README.ko.md)

On RTX 3080, two producer pipeline stages were fastest in all 14 pooled FP16/BF16 comparisons with odd K. The gains over the backend default ranged from 0.6–2.8%. All 12 aligned-K comparisons favored the default over two stages, with regressions of 3.5–10.4%. The depth is now an explicit `stages` parameter of `prepare_deep_splitk`. Omission keeps the existing backend default of three stages.

```python
from torch_gpu_optimization.linear.linear_splitk import prepare_deep_splitk

run = prepare_deep_splitk(activation, weight, stages=2)
output = run()
```

Each Triton candidate uses the same activation, aligned weight, reusable output and FP32 workspace. The producer uses four warps with a 16×32×64 tile. Changing its pipeline depth leaves the reduction launch and scratch unchanged within each shape. CUDA Graph values pool 11 batches of 50 replays across each of three independent, seeded processes. The sweep covers the omitted default and explicit depths 1–5. Explicit three and the omitted default compile with the same stage setting.

## Paired K validation

These additional inputs hold M, N and the partition count fixed within each pair. K+3 changes the masked tail and the activation row stride. It can also change the weight packing and physical stride, so the pair tests the combined layout change. Times are in µs.

| M × N × K | Splits | FP16 default | FP16 two stages | BF16 default | BF16 two stages |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 × 160 × 49,152 | 32 | 28.18 | 29.43 | 28.61 | 29.61 |
| 2 × 160 × 49,155 | 32 | 29.49 | 28.92 | 29.76 | 28.94 |
| 7 × 640 × 28,672 | 8 | 56.73 | 60.78 | 56.30 | 60.62 |
| 7 × 640 × 28,675 | 8 | 63.43 | 62.75 | 63.49 | 63.10 |
| 15 × 1,792 × 8,192 | 4 | 48.33 | 51.20 | 46.88 | 50.71 |
| 15 × 1,792 × 8,195 | 4 | 48.41 | 47.68 | 48.62 | 47.74 |

Across the additional odd-K cases, two stages beat the default in 14 of 18 individual process medians. The 15 × 1,792 × 8,195 case had a process in which two stages was about 21% slower in FP16 and 16% slower in BF16. The first group of tested shapes gave 23 of 24 individual odd-K wins. The data supports choosing two stages explicitly for measured workloads.

All 546 combinations passed initial execution and changed-input graph replay against a rounded FP64 reference (`atol=0.125`, `rtol=0.004` for FP16 and `0.008` for BF16). Initial maximum absolute differences were 0.25 and 2.0 respectively. The prepared API passed exact integer tests for aligned and odd K in both dtypes and rejected invalid depths before setup. [Correctness log](correctness.txt)

## Nsight Systems

The FP16 2 × 160 × (49,152 or 49,155) pair was profiled for 32 isolated replays per variant. Aligned K used 6 KiB and 12 KiB of dynamic shared memory with two and three stages. The producer medians were 25.75 and 25.03 µs. For odd K, two, three and five stages used 6, 10 and 18 KiB and producer medians were 26.23, 27.12 and 27.76 µs. These are launch resources and node durations. [Profiles](profile/) · [Launch resources](profile/launch-resources.csv)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `b3adae5`.

```bash
for dtype in fp16 bf16; do
  for seed in 1 2 3; do
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_deep_warp_bench --stage-sweep --dtype "$dtype" \
      --seed "$seed" --out "$dtype-seed-$seed.csv"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_deep_warp_bench --stage-sweep --stage-holdout \
      --dtype "$dtype" --seed "$seed" --out "$dtype-holdout-$seed.csv"
  done
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o stage-profile \
  python -m torch_gpu_optimization.linear.benchmarks.linear_deep_warp_bench --stage-holdout --case 1 --profile-stage 2
```

FP16 [first sweep](fp16-seed-1.csv) · [paired input sample](fp16-holdout-1.csv)

BF16 [first sweep](bf16-seed-1.csv) · [paired input sample](bf16-holdout-1.csv)
