# RTX 4090 ordered MoE combination with bounded workspace

Measured at commit `832c8fa` on an RTX 4090 with driver 560.28.03, Python 3.10.12, PyTorch 2.14.1+cu126, and Triton 3.8.0. The GPU was shared with other workloads. The same synthetic inputs and seed were used across three separate processes. Timed cases use FP16 activations and weights. Correctness checks also cover BF16, INT8, packed INT4, odd column tails, CUDA Graph replay after changes to assignments and probabilities, and bitwise repeatability with deterministic algorithms enabled. All checks and the grouped GEMM regression suite passed. [GPU telemetry](../cross-gpu/gpu-telemetry.csv) · [Regression log](grouped-gemm-test.log)

## Balanced 1,024-token, top-8 case

| Output combine method | Wall (µs) | CUDA Graph (µs) | Peak temporary allocation (MiB) |
|---|---:|---:|---:|
| Full ordered buffer | 136.25 | 149.08 | 20.06 |
| FP32 atomics | 153.96 | 160.27 | 8.13 |
| Ordered, 128 columns | 412.50 | 187.40 | 8.06 |
| Ordered, 256 columns | 251.99 | 165.38 | 10.06 |
| Ordered, 512 columns | 175.80 | 141.72 | 14.06 |

Each figure is the median across three processes. The 128-column option cuts peak temporary allocation by about **60%** versus the full ordered path, at **3.03× wall time** and **1.26× CUDA Graph time**. The 512-column option saves 6 MiB and measured slightly faster during graph replay on this shape, with higher wall time. At 256 tokens, 128-column stripes cut peak allocation from 2.51 to 1.26 MiB, and took 101.80 µs in balanced graph replay versus 65.68 µs for the full buffer. The trade-off depends on stripe size, workload, and timing mode.

[Run 1](run-1/moe-chunked-combine.csv) · [Run 2](run-2/moe-chunked-combine.csv) · [Run 3](run-3/moe-chunked-combine.csv) · [RTX 3080 runs](../../rtx3080/moe-chunked-combine.csv)

## Reproduce

The recorded measurements used source revision `832c8fa`. To rerun from the repository root, use the [CUDA 12.6 environment](../../../README.md#reproduce-the-benchmark).

```bash
repo="$PWD"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
for run in 1 2 3; do
  out="$repo/results/local/chunked-combine/run-$run"
  mkdir -p "$out"
  (cd "$out" && "$repo/.venv/bin/python" -m torch_gpu_optimization.moe.benchmarks.moe_chunked_combine_bench)
done
.venv/bin/python -m torch_gpu_optimization.grouped.checks.grouped_gemm_reference_check
```
