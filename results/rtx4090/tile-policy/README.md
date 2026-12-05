# RTX 4090 INT8 tile policy

The transition and held-out suites use the same clean source revision as the RTX 3080 baselines, `3e33d40`, with Python 3.10.12, PyTorch 2.14.1+cu126, Triton 3.8.0, and CUDA 12.6. The RTX 4090 ran driver 560.28.03 on a shared GPU. The RTX 3080 baseline ran driver 610.88. Each timing is a median of three measurements. These are project-kernel measurements with FP16 activations, INT8 expert weights, 32 experts, H=512, F=1,024, and precomputed top-k assignments.

The harness compares every timed path against the default output and checks that the auto path agrees bitwise with the configuration it selected. The original default, 16-row tile, 32-row tile, and policy selection are recorded as `default`, `sm86-small`, `medium`, and `auto`.

## Results

See also the [matched 576/640/704-token crossover suite](crossover/README.md).

The RTX 4090 run matched the weights, inputs, and allocation counts in all **198** archived RTX 3080 measurements across transition and held-out suites.

On RTX 4090, automatic selection reduced median CUDA Graph time versus the default in all **10 eligible held-out conditions**. Wall time improved in five. At 128 balanced tokens, graph time fell from **73.28 to 37.85 µs**, while wall time rose from **96.86 to 100.58 µs**. At 1,536 tokens the harness confirmed bitwise agreement with the default fallback.

For 384 and 512 tokens, the manually selected 16-row tile had the lowest graph time on the RTX 4090 under both routing distributions. The 32-row tile led at 768 tokens. The best measured tile can therefore differ from the current policy in the transition range.

### Exact cutoff on RTX 4090

The boundary suite verifies the last 16-row selection at 256 tokens and the first 32-row selection at 257 tokens. It uses top-4 routing and the same harness checks. The 16-row tile still had the lower explicit graph median at 257 tokens in both routing conditions, while auto remained faster than the default in graph replay. The measurements cover one GPU and the tested shape and routing distributions.

| Tokens and routing | Default graph (µs) | Explicit 16-row (µs) | Explicit 32-row (µs) | Auto graph (µs) | Auto rows |
|---|---:|---:|---:|---:|---:|
| 256, balanced | 85.07 | 64.69 | 68.79 | 62.16 | 16 |
| 256, skewed | 103.48 | 66.30 | 80.56 | 69.02 | 16 |
| 257, balanced | 90.05 | 65.40 | 66.57 | 67.58 | 32 |
| 257, skewed | 101.88 | 74.55 | 78.17 | 77.48 | 32 |

[RTX 4090 transition CSV](transition/moe-cross-gpu.csv) · [Held-out CSV](held-out/moe-cross-gpu.csv) · [Boundary CSV](boundary/moe-cross-gpu.csv) · [RTX 3080 baselines](../../rtx3080/tile-policy/) · [Matched-suite telemetry](gpu-telemetry.csv) · [Boundary telemetry](boundary/gpu-telemetry.csv)

## Reproduce

Use the [CUDA 12.6 environment](../../../README.md#reproduce-the-benchmark). Run the transition and held-out suites at `3e33d40` to match the archived RTX 3080 baseline. The boundary suite was added in `5951ef3`.

```bash
.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --suite transition --out results/local/tile-transition
.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --suite held-out --out results/local/tile-held-out
.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --suite boundary --out results/local/tile-boundary
```
