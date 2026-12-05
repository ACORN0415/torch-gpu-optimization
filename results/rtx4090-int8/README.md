# RTX 4090 weight-only INT8 MoE

Measured the W8A16 expert forward and short-batch tile sweep from upstream commit `46fbef2` using an RTX 4090 (SM 8.9, driver 560.28.03), Python 3.10.12, PyTorch 2.14.1+cu126, and Triton 3.8.0. The GPU was shared with other workloads. Inputs are synthetic with precomputed top-k assignments. Weight packing takes place before timing. The sweep compares only project kernels on the same CUDA 12.6 environment.

## FP16 versus INT8 weights

Each timing is the median of three separate processes. Resident weight memory includes INT8 per-channel scales. Peak temporary allocation was the same between FP16 and INT8 for each matched shape. The FP16/BF16 quantized-reference checks, zero weight-column check, and CUDA Graph replay after routing updates passed in all three processes.

| Tokens | Resident weights, FP16 → INT8 (MiB) | Wall, FP16 → INT8 (µs) | Graph, FP16 → INT8 (µs) | Relative L2 error |
|---:|---:|---:|---:|---:|
| 16 | 6.00 → 3.04 | 96.76 → 96.15 | 20.34 → 23.05 | 1.270% |
| 64 | 96.00 → 48.31 | 172.46 → 95.44 | 181.06 → 74.97 | 1.330% |
| 256 | 96.00 → 48.31 | 185.23 → 116.15 | 197.60 → 105.43 | 1.325% |
| 1,024 | 216.00 → 108.47 | 490.90 → 494.40 | 526.88 → 529.41 | 1.372% |

The 64- and 256-token cases improved in both timing modes. At 1,024 tokens the weight savings remained, with similar latency. These error figures describe expert outputs on the tested synthetic inputs.

[Run 1](run-1/moe-int8.csv) · [Run 2](run-2/moe-int8.csv) · [Run 3](run-3/moe-int8.csv)

## Tile validation

The 36-pair search used 64 tokens, 32 experts, and balanced and skewed top-2 routing. It selected **16×128×64** for gate/up (4 warps, 2 stages) and **16×128×32** for down (4 warps, 3 stages). The archived RTX 3080 configuration uses 16×128×64 for both. Here both configurations improved graph latency over the project default in all eight validation cases. The RTX 3080 configuration was faster than the Ada-selected pair in six of eight graph comparisons, including five of six held-out comparisons. Wall timings stayed within 5% of the default. The archived configuration remains a strong candidate for this workload on Ada.

The table shows CUDA Graph GPU time in µs. Each cell is the median of three fresh seeds. The held-out token counts are 32, 96, and 256.

| Tokens and routing | Default | Ada-selected | Archived RTX 3080 tiles |
|---|---:|---:|---:|
| 32, balanced | 57.45 | 33.99 | 33.01 |
| 32, skewed | 56.19 | 37.14 | 32.41 |
| 64, balanced | 69.96 | 34.44 | 35.38 |
| 64, skewed | 72.45 | 36.33 | 33.70 |
| 96, balanced | 69.05 | 34.74 | 31.43 |
| 96, skewed | 90.76 | 36.17 | 37.41 |
| 256, balanced | 88.41 | 63.02 | 60.91 |
| 256, skewed | 105.55 | 75.18 | 74.35 |

[Tile sweep](moe-int8-tile-sweep.csv) · [Validation and wall timings](moe-int8-tile-validation.csv)

## Reproduce

From the repository root, use the [documented PyTorch CUDA 12.6 environment](../../README.md#reproduce-the-benchmark).

```bash
repo="$PWD"
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
out="$repo/results/local-int8"
for run in 1 2 3; do
  mkdir -p "$out/run-$run"
  (cd "$out/run-$run" && "$repo/.venv/bin/python" -m torch_gpu_optimization.moe.benchmarks.moe_quantization_bench)
done
(cd "$out" && "$repo/.venv/bin/python" -m torch_gpu_optimization.moe.benchmarks.moe_int8_tile_tune \
  --project-only --compare-rtx3080-tiles)
```
