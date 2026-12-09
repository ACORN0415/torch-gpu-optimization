# RTX 4090 benchmark

[RTX 4090 IEEE linear and sparse follow-up](ieee-sparse-followup/) covers packed IEEE weights, hybrid SDDMM, and native SpMM comparisons.

[RTX 4090 pitched SDDMM and narrow SpMM](sddmm-pitch-followup/) covers direct producer writes, INT8 quantization, bitmap plans and narrow tiles.

[RTX 4090 CSR attention follow-up](csr-attention-followup/) covers online CSR scheduling, QK tiling and packed QKV.

[RTX 4090 CSR attention on graph masks](sparse-long-rows/) covers rows above 1,024 entries, tensor planners, per-degree launches and timings against Fused3S and turbo-gnn.

Quantized expert forward benchmarks are documented in the [INT8 report](../rtx4090-int8/README.md) and [packed INT4 report](int4/README.md).

One GeForce RTX 4090 (Ada, compute capability 8.9, 24 GiB) on Linux, measured on 2026-12-04. The reference source revision is `a53f8b0a0c2a5f62bd8f7567a8c60cf4da656006`. The runtime stack is Python 3.10.12, NVIDIA driver 560.28.03, PyTorch 2.14.1+cu126, and Triton 3.8.0. The GPU also served desktop and CUDA workloads during the run. [GPU telemetry](gpu-telemetry.csv) reports device-wide samples every two seconds. [Command status](status.csv) lists the exit codes. Compare implementations within each workload first. The archived RTX 3080 measurements are from a separate host and driver, and some archived MoE CSVs aggregate more process runs.

The inputs are synthetic. Wall timings and CUDA Graph timings measure different execution paths. Peak allocated bytes refer to the PyTorch allocator as reported by each harness, so they do not include other processes' VRAM. The tile search compares the project kernels on this CUDA 12.6 environment using `--project-only`. The vLLM 0.34.0 / CUDA 13.2 setup used for the archived vLLM comparison was outside this run.

[RTX 4090 Split-K and hybrid attention follow-up](splitk-attention-followup/) covers CUTLASS, deterministic scheduling, direct BF16 output and QK feature tiles.

## Histogram and grouped GEMM

With 4,194,304 labels, the fixed Triton histogram wins on skewed inputs, while the fastest uniform-input implementation depends on the bin count. All four implementations agreed on the 18 tested inputs. Triton and fixed-range `histc` passed CUDA Graph replay after updating the input. `bincount` failed at a device-to-host copy. [Timings](histogram.csv) · [Correctness log](histogram.log)

| Bins and distribution | `bincount` µs | Fixed `histc` µs | Triton µs | Fastest |
|---|---:|---:|---:|---|
| 64, uniform | 62.07 | 33.47 | 24.31 | Triton |
| 1,024, uniform | 50.69 | 23.25 | 33.57 | Fixed `histc` |
| 64, 90% in one bin, shuffled | 415.21 | 389.06 | 25.69 | Triton, 15.15× faster than fixed `histc` |
| 1,024, 90% in one bin, shuffled | 449.16 | 423.21 | 32.98 | Triton, 12.83× faster than fixed `histc` |

PyTorch FP16 `grouped_mm` matched the reference, transferred offsets from device to host, and failed CUDA Graph capture. The three Triton schedulers passed replay after changing offsets. With 8 groups, 4,096 rows, K=1,024, N=1,408, and 64×128 tiles, direct lookup was fastest for both routing distributions. In the skewed case the archived RTX 3080 instead favored the GPU-built map. [Profiler](grouped-mm-probe.log) · [Graph timings](grouped-gemm-graph.csv)

| Routing | Persistent graph µs | Direct graph µs | GPU-built map graph µs |
|---|---:|---:|---:|
| Balanced | 83.03 | 77.33 | 79.18 |
| Skewed | 86.70 | 80.57 | 81.72 |

Fusing token gathers consistently reduced peak allocation from **76 to 44 MiB** on the 16,384-assignment, skewed, shuffled workload. The three separate → fused wall readings were **391.94 → 507.58 µs**, **391.26 → 361.66 µs**, and **430.03 → 416.97 µs**. The direction changed across runs on this shared GPU. The archived RTX 3080 run on the same workload showed 971.25 → 875.18 µs. CUDA Graph replay passed after changing token IDs and offsets. [Run 1](grouped-gemm-gather.csv) · [Run 2](grouped-gemm-gather-repeat-2.csv) · [Run 3](grouped-gemm-gather-repeat-3.csv)

## MoE forward and routing

| Workload | Baseline → fused wall time | Baseline → fused graph GPU time | Peak allocation |
|---|---:|---:|---:|
| 1,024 tokens, skewed top-4, SwiGLU fused into 64×128 gate/up | 164.00 → 151.39 µs | — | 24.03 → 12.03 MiB |
| 1,024 tokens, balanced top-8, ordered combine → FP32 atomics | 147.00 → 166.84 µs | — | 20.06 → 8.13 MiB |
| 128 tokens, 32 experts, balanced top-4, expert forward with fused sort | 103.32 → 89.69 µs | 45.54 → 29.90 µs | 772.5 → 772.5 KiB |
| 32 tokens, 32 experts, top-2, router top-k plus normalization | 12.91 → 17.83 µs | 8.82 → 1.12 µs | 2 → 1 KiB |
| 32 tokens, 32 experts, top-2, projection and routing | 36.00 → 25.60 µs | 3.33 → 2.39 µs | 3 → 1 KiB |
| 256 tokens, 128 experts, top-4, projection and routing | 30.55 → 33.17 µs | 4.82 → 6.21 µs | 72 → 8 KiB |

The SwiGLU row includes routing preparation and compares identical tiles. The router-only fusion reduces GPU time under CUDA Graph replay, while eager wall time increases at the highlighted shape. The projection fusion beats separate operations at 32 tokens but costs GPU time at the 256-token, 128-expert shape. These comparisons use medians from each harness. [SwiGLU](moe-forward-epilogue.csv) · [Combine](moe-combine.csv) · [Sort](moe-route.csv) · [Top-k](moe-router.csv) · [Projection](moe-linear-router.csv)

## Ada projection tile sweep

The 40 trials used 2,048 tokens, 32 experts, and balanced top-4 routing. The fastest tested pair used gate/up **64×128×64** (4 warps, 2 stages) and down **128×64×32** (4 warps, 3 stages), yielding 445.44 µs in the sweep. The default uses 64×128×32 for both projections (4 warps, 3 stages). Each validation row is the median across three fresh seeds. The selected tiles improved wall time in five of six workloads but regressed on the held-out 2,304-token balanced case. These measurements support selecting tiles by workload. [Sweep](moe-tile-sweep.csv) · [Validation](moe-tile-validation.csv)

| Tokens and routing | Default → tuned wall µs | Default → tuned graph GPU µs |
|---|---:|---:|
| 1,792, balanced | 520.74 → 498.21 | 458.69 → 470.43 |
| 1,792, skewed | 669.23 → 548.56 | 615.82 → 537.03 |
| 2,048, balanced | 515.69 → 470.62 | 467.76 → 441.80 |
| 2,048, skewed | 676.13 → 597.42 | 749.52 → 584.19 |
| 2,304, balanced | 546.35 → 624.42 | 546.60 → 589.98 |
| 2,304, skewed | 721.54 → 654.30 | 710.29 → 640.86 |

## Reproduce

Run from the repository root with the environment from [the main README](../../README.md#reproduce-the-benchmark). This example writes to a separate output directory.

```bash
repo="$PWD"
out="$repo/results/local"
python="$repo/.venv/bin/python"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
bash scripts/probes/run_histogram.sh "$out"
(
  cd "$out"
  modules=(
    grouped.benchmarks.grouped_mm_probe
    grouped.checks.grouped_gemm_test
    grouped.benchmarks.grouped_gemm_bench
    grouped.benchmarks.grouped_gemm_graph_bench
    grouped.benchmarks.grouped_gemm_gather_bench
    moe.benchmarks.moe_forward_bench
    moe.benchmarks.moe_combine_bench
    moe.benchmarks.moe_route_bench
    moe.benchmarks.moe_router_bench
    moe.benchmarks.moe_linear_router_bench
  )
  for module in "${modules[@]}"; do
    "$python" -m "torch_gpu_optimization.$module"
  done
  "$python" -m torch_gpu_optimization.grouped.checks.grouped_gemm_reference_check
  "$python" -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_reference_bench --csv claude-grouped-gemm.csv
  "$python" -m torch_gpu_optimization.moe.benchmarks.moe_forward_bench --epilogue
  "$python" -m torch_gpu_optimization.moe.benchmarks.moe_tile_tune --project-only
)
```

[RTX 4090 follow-up](coverage/README.md) covers matched vLLM output combination, grouped GEMM scheduling, fused Linear/GELU and torchao comparisons.

[RTX 4090 linear and sparse validation](runtime-coverage/README.md) adds biased MLP, Split-K, dense INT8, residual RMSNorm, SpMM, SDDMM and sparse attention measurements.
