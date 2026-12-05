# RTX 4090 packed INT4 MoE

Measured upstream commit `c79d0a2`, which includes the packed INT4 path introduced in `9cd152b`. The environment was Linux, Python 3.10.12, PyTorch 2.14.1+cu126, Triton 3.8.0, and an RTX 4090 (SM 8.9, driver 560.28.03). Other workloads shared the GPU. [Device](gpu-targets.csv) · [Primary run telemetry](gpu-telemetry.csv) · [Group sweep telemetry](group-sweep-telemetry.csv)

The benchmark uses synthetic expert inputs, FP16 activations, and precomputed top-k assignments with skewed routing. Packing takes place before measurement. Each timing is the median from three separate processes with the same seed. Weight sizes include quantization scales. Output error is the relative L2 norm versus this benchmark's FP16 expert output.

The packed reference checks passed for FP16/BF16, odd K, zero weight channels, ordered and atomic combination, and CUDA Graph replay after changing routes. The grouped GEMM regression suite also passed. [Regression test log](grouped-gemm-test.log)

## FP16, INT8, and INT4 with 64-channel groups

| Tokens | Weights | Resident weights (MiB) | Wall (µs) | CUDA Graph (µs) | Relative L2 error |
|---:|---|---:|---:|---:|---:|
| 32 | FP16 | 6.00 | 93.56 | 20.62 | — |
| 32 | INT8 | 3.04 | 94.97 | 23.21 | 1.282% |
| 32 | INT4 | 1.69 | 103.40 | 54.85 | 19.132% |
| 256 | FP16 | 96.00 | 185.04 | 199.52 | — |
| 256 | INT8 | 48.31 | 113.96 | 100.50 | 1.325% |
| 256 | INT4 | 27.00 | 229.33 | 231.79 | 18.986% |
| 1,024 | FP16 | 216.00 | 491.75 | 526.02 | — |
| 1,024 | INT8 | 108.47 | 493.55 | 523.86 | 1.370% |
| 1,024 | INT4 | 60.75 | 853.73 | 790.68 | 18.956% |

At 1,024 tokens, INT4 used 44% less resident weight memory than INT8, with 1.73× the wall time and 1.51× the CUDA Graph time. All formats used the same peak temporary allocation for each matched shape. [Run 1](run-1/moe-int4.csv) · [Run 2](run-2/moe-int4.csv) · [Run 3](run-3/moe-int4.csv)

## Group size sweep

At 1,024 tokens, increasing the group size reduced resident weight memory and increased output error. Graph time stayed near 0.79 ms for all three group sizes, compared with 0.52–0.54 ms for the INT8 baselines run in the same batches. The 64-channel group's wall median was higher in the separate primary batch. Graph measurements gave a more consistent picture across group sizes on the shared GPU.

| INT4 channels per scale | Resident weights (MiB) | Wall (µs) | CUDA Graph (µs) | Relative L2 error |
|---:|---:|---:|---:|---:|
| 32 | 67.50 | 733.57 | 790.96 | 17.068% |
| 64 | 60.75 | 853.73 | 790.68 | 18.956% |
| 128 | 57.38 | 734.32 | 787.92 | 20.690% |

[32-channel group runs](group-32) · [128-channel group runs](group-128)

## Reproduce

From the repository root, set up the [PyTorch CUDA 12.6 environment](../../../README.md#reproduce-the-benchmark) and run:

```bash
repo="$PWD"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
out="$repo/results/local-int4"
for group in 64 32 128; do
  for run in 1 2 3; do
    target="$out/group-$group/run-$run"
    mkdir -p "$target"
    (cd "$target" && "$repo/.venv/bin/python" -m torch_gpu_optimization.moe.benchmarks.moe_int4_bench --group-size "$group")
  done
done
.venv/bin/python -m torch_gpu_optimization.grouped.checks.grouped_gemm_reference_check
```
