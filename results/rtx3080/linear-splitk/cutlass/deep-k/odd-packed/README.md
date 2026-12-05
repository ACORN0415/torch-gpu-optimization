# Prepared Split-K for odd deep-K shapes

[한국어](README.ko.md)

`prepare_deep_splitk` binds fixed weights, a reusable FP32 Split-K buffer, and an FP16/BF16 output. Preparation aligns the weight rows when needed. Each call reads the current activation and handles the final masked K tile separately. The activation can optionally be aligned with an in-call copy. For these shapes the fastest prepared path left activations in their original layout. The general Split-K API keeps its existing defaults.

```python
from torch_gpu_optimization.linear.linear_splitk import prepare_deep_splitk

run = prepare_deep_splitk(activation, weight, splits=32)
output = run()
```

The split count above is the measured choice for 3 × 255 × 32,771. Omitting it uses the shape-based selector. Update activations in place and keep weights fixed for the lifetime of the binding. The binding reuses its output, so callers should consume it before running again.

## RTX 3080 results

Pooled CUDA Graph median in µs across 21 batches per variant. Each batch averages 50 replays. The two prepared columns include separate split selections. The final column includes a fresh activation copy on every replay.

| M × N × K | PyTorch | PyTorch aligned W | Best unprepared Triton | Prepared W (splits) | Prepared W and live A copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 × 255 × 32,771 | 33.26 | 35.35 | 32.48 | 30.29 (32) | 32.19 |
| 1 × 191 × 65,539 | 43.46 | 43.64 | 48.74 | 41.53 (64) | 44.03 |
| 5 × 513 × 24,579 | 60.42 | 61.81 | 47.94 | 41.47 (16) | 44.01 |
| 12 × 1,025 × 12,291 | 45.22 | 45.94 | 49.09 | 41.98 (8) | 43.95 |

On 3 × 255 × 32,771, splitting K 32 ways and separating its masked suffix lowered replay time from 36.72 µs in the 16-split masked control to 32.48 µs. Aligning the fixed weight lowered it to 30.29 µs with the same 32 splits. Both operand layouts preserve the logical dimensions. PyTorch also ran with the aligned weight, and the CUTLASS baseline used in the preceding study requires eight-element alignment and does not support these exact odd strides.

| M × N × K | Full preparation, µs | Aligned weight, MiB | Estimated calls to amortize |
| --- | ---: | ---: | ---: |
| 3 × 255 × 32,771 | 134.71 | 16.00 | 62 |
| 1 × 191 × 65,539 | 156.49 | 23.92 | 82 |
| 5 × 513 × 24,579 | 168.74 | 24.17 | 27 |
| 12 × 1,025 × 12,291 | 155.69 | 24.27 | 49 |

The preparation median is from 21 synchronized CPU timers after three warmups with a supplied output. It includes weight allocation and copy, validation and workspace allocation. It excludes JIT warmup and CUDA Graph capture. The call estimate divides preparation time by the replay-time savings versus the faster of unprepared Triton and PyTorch, then rounds up to the next whole call. The aligned weight is a separate allocation on these shapes and is additional storage if the original is kept.

All 336 seed–shape–method combinations passed FP64-rounded FP16 checks for initial execution and changed-input graph replay (`atol=0.125, rtol=0.002`, maximum initial difference 0.25). Independent review checked the plan and raw results. Separate FP16 and BF16 checks exercised pitched buffers, live activation changes, and both one- and eight-partition paths. [Correctness log](correctness.txt)

## Nsight Systems

At 3 × 255 × 32,771, the partial/reduction median times for 32 eager calls were 34.82/1.89 µs for the 16-split masked control, 29.07/2.56 µs for the unprepared 32-split path, and 26.63/2.59 µs for the prepared weight path. At 1 × 191 × 65,539 the prepared Triton kernels took 37.89/3.17 µs versus 42.56/1.79 µs for PyTorch with aligned weights. These are kernel durations, collected separately from the table. [Profiles](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `5e1e321`.

```bash
for seed in 1 2 3; do
  OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_deep_odd_bench --seed "$seed" --out "seed-$seed.csv"
done
PYTHONPATH=src OMP_NUM_THREADS=2 python results/rtx3080/linear-splitk/cutlass/deep-k/odd-packed/setup_cost.py > setup.csv
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --sample=none -o odd-splitk python -m torch_gpu_optimization.linear.benchmarks.linear_deep_odd_bench --case 0 --profile prepared-weight-32
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv) · [Preparation data](setup.csv)

[Padded CUTLASS comparison for these odd shapes](padded-cutlass/)
