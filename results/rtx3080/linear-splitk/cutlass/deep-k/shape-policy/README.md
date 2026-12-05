# Shape-based Split-K selection for small-M FP16 GEMM

[한국어](README.ko.md)

`deep_splitk_config(M, N, K, sm_count)` selects an explicit configuration for `linear_splitk`. It uses a 16×32 output tile and 64-wide K tiles. It targets about 2.5 output CTAs per SM, rounds the split count to a power of two, limits it to 128, and limits it by K so a full partition has at least 16 K tiles. It uses the ordinary unsplit kernel when the selected split count is one. Selection uses dimensions and SM count at plan time. Callers can continue using the existing explicit or default parameters.

```python
import torch
from torch_gpu_optimization.linear.linear_splitk import deep_splitk_config, linear_splitk

m, k = activation.shape
n = weight.shape[0]
settings = deep_splitk_config(m, n, k, torch.cuda.get_device_properties(activation.device).multi_processor_count)
output = linear_splitk(activation, weight, **settings)
```

The policy requires 1–16 output rows and K of at least 4,096. The nine evaluation shapes were excluded from the earlier tile sweep used to derive the rule. None of the evaluation times were used to change the selection rule.

## Results

| M × N × K | Selected splits | Selected µs | Best other Triton µs | Best CUTLASS µs | PyTorch µs | Selected scratch KiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 32 × 196,608 | 128 | 24.35 | 24.15 | 38.24 | 25.70 | 16.00 |
| 1 × 96 × 81,920 | 64 | 27.67 | 27.42 | 31.83 | 30.23 | 24.00 |
| 2 × 256 × 49,152 | 16 | 40.39 | 40.14 | 44.09 | 42.23 | 32.00 |
| 7 × 640 × 28,672 | 8 | 56.57 | 56.48 | 61.05 | 60.21 | 140.00 |
| 12 × 1,280 × 12,288 | 4 | 49.50 | 49.58 | 52.80 | 113.89 | 240.00 |
| 15 × 1,792 × 8,192 | 4 | 46.92 | 46.86 | 52.49 | 57.90 | 420.00 |
| 3 × 255 × 32,771 | 16 | 36.70 | 31.93 | — | 32.69 | 47.81 |
| 16 × 4,096 × 4,096 | 1 | 50.75 | 54.62 | 57.96 | 54.70 | 0.00 |
| 1 × 2,048 × 4,096 | 2 | 28.20 | 28.45 | 30.39 | 31.60 | 16.00 |

On the eight aligned shapes, the policy was at most 0.90% slower than the best measured Triton option and faster than the best tested CUTLASS and PyTorch pooled medians. Several sweep entries execute the same configuration as the policy. Their small differences reflect separate timing samples. On the odd-stride shape, the policy was 14.9% slower than the best tried Triton choice and 12.3% slower than PyTorch. The 16-split choice used 47.81 KiB versus 92.64 KiB for the faster 32-split alternative on that shape.

At 12 × 1,280 × 12,288, the rule used 240 KiB compared with 480 KiB for the fastest CUTLASS plan and lowered latency from 52.80 to 49.50 µs. At 16 × 4,096 × 4,096, the policy selected one split, used zero partial workspace, and had a 50.75 µs pooled median. The PyTorch comparison varied by process on that case and on the smallest aligned output.

All 1,464 supported records passed both the original and changed-input replay checks against the FP64 reference rounded to FP16 (`atol=0.125, rtol=0.002`). The initial maximum absolute difference was 0.5. Integer-input FP16 and BF16 checks also ran with pitched views and reusable output, including a caller-owned split buffer and an unsplit case. [Correctness log](correctness.txt)


The reference uses the same FP16 operands and output storage with FP32 accumulation. Timings are medians over 21 batches in three independent seeded processes. Each batch replays the same CUDA Graph 50 times. The values exclude setup and plan selection. Workspace records bytes in the FP32 partial buffer and omits input, output, allocator overhead and PyTorch internal workspace. The shape with odd N and K was evaluated on PyTorch and Triton. Its native CUTLASS plans require eight-element vector alignment.

On the Ryzen 5 5600 with Python 3.10.12, calling the selector on four representative shapes took 2.49–2.54 µs per call (seven batches of 100,000 calls per shape, median). The benchmark computes settings once per shape before graph capture.

## Nsight Systems

On 12 × 1,280 × 12,288, Triton’s median partial and reduction kernel times were 47.07 and 1.87 µs. CUTLASS took 51.59 and 2.72 µs. On the odd-stride shape, Triton took 34.37 and 1.92 µs, while PyTorch took 32.53 and 2.18 µs. Each profile covers 32 eager calls and was collected separately from the graph timings. [Profiles](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, CUDA compiler 12.6.85, CUTLASS v3.8.0, source `f12d570`. [Build instructions](../README.md#reproduce)

```bash
for seed in 1 2 3; do
  OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench --deep-k-policy \
    --library /tmp/cutlass-linear.so --seed "$seed" --out "/tmp/policy-seed-$seed.csv"
done
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv)
