# Matched INT8 tile crossover benchmark

This suite compares FP16 activation / INT8 weight expert forward at **576, 640, and 704 tokens**, with balanced and skewed top-4 routing. Both projections use the same tile. The harness compares the 16-row and 32-row configurations against the default and the current auto policy. It checks numerical agreement against the default and bitwise agreement between auto and its selected explicit tile.

## Reproduce on RTX 3080 or RTX 4090

Run benchmark source commit `99f8de8b9cb5b1341733a535aa25a2fd73b1de32` with Python 3.10.12, PyTorch 2.14.1+cu126, and Triton 3.8.0. From that checkout use the [CUDA 12.6 environment](../../../../README.md#reproduce-the-benchmark) and retain each process's output separately.

```bash
out=$(mktemp -d "${TMPDIR:-/tmp}/moe-tile-crossover.XXXXXXXX")
for run in 1 2 3; do
  .venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_cross_gpu_bench --suite crossover --repeats 3 --out "$out/run-$run"
done
printf '%s\n' "$out"
```

Match the source revision, Python and library versions, fixture hash, and row-level `input_hash` for each `(tokens, top_k, routing)` across GPUs before comparing. Compare `sm86-small` (16 rows) with `medium` (32 rows) within each workload. The three measurements in each process are repeated across three separate processes. Wall and CUDA Graph results measure different execution modes.

## RTX 4090 results

Ran on driver 560.28.03 with other GPU workloads active. All 216 measurements passed the harness output checks, and all three processes recorded the same clean source commit and fixture hashes. Each cell below is the median of nine measurements. The final column counts the processes whose median graph time favored 32 rows.

| Tokens and routing | Graph 16 / 32 (µs) | Wall 16 / 32 (µs) | Graph wins for 32 rows |
|---|---:|---:|---:|
| 576, balanced | **101.57** / 114.93 | 112.34 / 113.00 | 0/3 |
| 576, skewed | 116.98 / **107.69** | 120.25 / 111.90 | 2/3 |
| 640, balanced | **108.52** / 113.58 | 116.32 / 115.49 | 1/3 |
| 640, skewed | 126.63 / **106.32** | 124.23 / 115.45 | 3/3 |
| 704, balanced | 125.44 / **109.72** | 124.30 / 114.17 | 3/3 |
| 704, skewed | 130.55 / **118.34** | 127.47 / 118.13 | 3/3 |

For balanced routing the pooled graph winner changes between 640 and 704 tokens. For skewed routing, the 32-row tile leads in the pooled graph results by 576 tokens, though the process-level ranking at 576 is mixed. At 704 tokens, all three processes favor 32 rows in both routing distributions, in both timing modes. Peak temporary allocation is equal for the two explicit tiles in each matched condition. Compare against matched RTX 3080 data before choosing a device-specific cutoff.

[Run 1](run-1/moe-cross-gpu.csv) · [Run 2](run-2/moe-cross-gpu.csv) · [Run 3](run-3/moe-cross-gpu.csv) · [Environment](run-1/environment.json) · [GPU telemetry](gpu-telemetry.csv)
