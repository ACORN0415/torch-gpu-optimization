# Packed weights for fixed-order FP32 linear

[한국어](README.ko.md)

`pack_linear_ieee_weight(weight)` gives a logical N×K view backed by contiguous K×N storage. Adjacent output columns can load adjacent low-precision weights at each K position. The SM86 selector uses one activation row and 128 output columns per CTA for FP16/BF16 at batch one or two, with at least 2,048 output columns and 128 CTAs per activation row over the K partitions. Other packed configurations use the tiled IEEE kernel. Both kernels retain the fixed contiguous K intervals and ascending FP32 reduction used by the [row-major implementation](../). The packed layout applies the same register-upcast principle studied for fixed-order inference. [Cooper et al., 2026](https://arxiv.org/abs/2609.25624)

At fixed K and interval size, the single-row kernel applies one IEEE FMA per K position in ascending order. It also executes the zero padding used by the final tiled IEEE dot. The focused tests cover FP16/BF16, pitches, the batch cutoff, live packed and original weight changes during CUDA Graph replay, empty shapes, signed zero and large flattened grids. An independent offline compilation checked ordinary and flattened cases on SM86 and SM89. The real timing and bitwise results here are for SM86.

The benchmark feeds identical input values to the five methods. It measures one-time synchronized packing separately from repeated execution. When the packed buffer replaces the original low-precision representation, steady-state weight storage has the same byte count. Retaining the original adds another low-precision copy. The CSV gives that extra copy size separately from split scratch and records the peak allocation during the packing call.

Bind the packed weights once and reuse the returned callable:

```python
from torch_gpu_optimization.linear.linear_ieee import pack_linear_ieee_weight, prepare_linear_ieee

packed_weight = pack_linear_ieee_weight(weight)
run = prepare_linear_ieee(activation_fp32, packed_weight)
result = run()
```

## RTX 3080 results

The primary sweep used 10 shapes, two weight formats and three seeds, for 60 conditions. The second session repeated 30 conditions. The packed and row-major IEEE outputs matched bit for bit before and after the Graph input change. The packed path reduced Graph time in all 90 conditions versus row-major IEEE and in 87 of 90 versus PyTorch casting on every call. It beat cached FP32 PyTorch in 39 of 90. The PyTorch methods use their own FP32 reduction orders.

| BF16, 1×4,096×4,096 | Primary Graph time | Repeat Graph time |
| --- | ---: | ---: |
| Packed IEEE | 50.85 µs | 50.75 µs |
| Row-major IEEE | 360.35 µs | 362.59 µs |
| PyTorch cached | 94.34 µs | 93.98 µs |
| PyTorch cast per call | 245.66 µs | 245.31 µs |

Each table entry is the median of three seed medians. The one-time pack weighed 32 MiB at peak and took 315–337 µs across the two sessions. The packed IEEE path had 128 KiB of split scratch. If counting just the pack as added setup, the measured median Graph savings repay it in about two calls versus row-major IEEE or casting PyTorch, and about eight calls versus cached PyTorch. The cached PyTorch one-time conversion is excluded from this estimate.

For the same shape, the Nsight Systems partial kernel median fell from 405.132 µs for row-major to 50.211 µs for packed. The packed reducer took 1.729 µs and the captured PyTorch cached kernel took 94.147 µs. Each summary contains 32 launches. [Matched timings](summary.csv) · [Main measurements](primary.csv) · [Repeat](repeat.csv) · [Nsight summaries](profile/) · [Correctness](correctness.txt)

The forced comparison covers 792 paired cases with identical packed weights, split and reducer. In all 60 shape, precision and split groups where the selector uses the single-row kernel, its median paired Graph reduction versus tiled execution was **24.74–48.47%**. The selector is conservative near the crossover, including some held-out tiled cases where the single-row kernel was faster. [Forced-schedule summary](schedules-summary.csv)

## Reproduce

From the repository root with the [source environment](../../../../README.md#repository-layout):

```bash
python -m torch_gpu_optimization.linear.checks.linear_ieee_check
module=torch_gpu_optimization.linear.benchmarks.linear_ieee_bench
python -m "$module" --packed --shapes 1x1024x1024 1x4096x4096 2x2049x1537 4x2048x2051 7x3072x1024 \
  8x4096x4096 9x4096x4096 17x1024x1024 32x4096x4096 64x2048x2048 \
  --dtypes fp16 bf16 --seeds 1 2 3 --out primary.csv
python -m "$module" --packed --shapes 1x4096x4096 4x2048x2051 8x4096x4096 9x4096x4096 17x1024x1024 \
  --dtypes fp16 bf16 --seeds 1 2 3 --order-seed 941 --out repeat.csv
```

To profile, use `--packed --shapes 1x4096x4096 --dtypes bf16 --seeds 1 --profile packed-ieee` in place of the CSV arguments. Capture the CUDA profiler API range with CUDA Graph node tracing in Nsight Systems.

The [forced-schedule benchmark](../../../../src/torch_gpu_optimization/linear/benchmarks/linear_ieee_packed_schedule_bench.py) holds the packed tensor, split length and reducer fixed. Its manifest files give the exact arguments for each sweep:

```bash
python -m torch_gpu_optimization.linear.benchmarks.linear_ieee_packed_schedule_bench --out schedules.csv
```
