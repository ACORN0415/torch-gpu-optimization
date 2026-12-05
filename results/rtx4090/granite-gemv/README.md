# Granite single-token W8A16 GEMV on RTX 4090

This experiment uses the same [pinned checkpoint and WikiText inputs](../granite-moe/README.md) as the earlier Granite runs. The RTX 4090 was shared and ran driver 560.28.03, PyTorch 2.14.1+cu126, and Triton 3.8.0.

The prototype processes each top-k assignment directly, in the router's original order. Each program reads contiguous INT8 columns of weights, converts codes into FP32 registers, reduces products over K, then applies the per-output scale. It preserves the existing SwiGLU rounding and ordered FP32 weighted combination. A single-token assignment does not need the grouped sorter. These measurements describe the original benchmark prototype. The [merged runtime follow-up](runtime128/README.md) evaluates the runtime opt-in and longer outputs.

## Projection breakdown

The projection probe uses synthetic Granite-shaped inputs, top-8 assignments, and 24 separate weight sets per projection. This streams more data per replay than fits in the 4090 L2. CUDA events measure nine batches of graph replays. The streaming checksums are read-throughput proxies. Their reduction and instruction mix differ from GEMM, so the times do not isolate individual memory stalls or the legacy INT8-to-FP16 conversion instruction. The preconverted FP16 control removes in-kernel conversion and scaling at the cost of twice the weight bytes.


| Projection | INT8 read proxy (µs) | INT8→FP32 read proxy (µs) | Preconverted FP16 GEMM (µs) | Existing W8A16 (µs) | GEMV (µs) |
|---|---:|---:|---:|---:|---:|
| Gate/up, 8 MiB of INT8 weights | 9.962 | 10.086 | 32.333 | 35.955 | 10.611 |
| Down, 4 MiB of INT8 weights | 5.666 | 5.756 | 13.308 | 12.378 | 5.943 |

The read proxies total about one-third of baseline projection time. Adding FP32 conversion to the streaming proxy changed little, and preconversion with a larger FP16 representation did not consistently help. The dominant difference in these probes is the single-row projection implementation. The small GEMV runs near the streaming proxy while preserving packed weights. The real-model GPU profile shows 48 projection launches per decoded token in both paths. Across three profiles their summed durations are **1.261–1.263 ms** for grouped GEMM and **0.425–0.440 ms** for GEMV. The end-to-end change also avoids the original expert sort. [Projection data](projection.csv) · [Baseline GPU profile](run-3/int8-kernels.csv) · [GEMV GPU profile](run-3/gemv-kernels.csv)

## Same-prompt decode

The benchmark interleaves W8A16 and GEMV on four prompts at three lengths. Each result pools five repeats across three fresh processes and four prompts. The first-token path is W8A16 in both modes. Subsequent tokens use the KV cache and a shared teacher-forced continuation. The GEMV path won all **36** prompt/process decode median comparisons.

| Prompt tokens | W8A16 first / decode (ms) | GEMV first / decode (ms) | Decode reduction |
|---:|---:|---:|---:|
| 128 | 11.251 / 9.438 | 11.157 / 7.350 | 22.1% |
| 512 | 11.330 / 9.514 | 11.439 / 7.432 | 21.9% |
| 2,048 | 22.416 / 9.425 | 22.388 / 7.386 | 21.6% |

All 144 teacher-forced next-token argmax choices matched in each process. Maximum relative L2 error across prompt continuations was **1.793%**, maximum absolute logit error was **0.7114**, and mean NLL changed by **−0.00082**. The experiment covers one model and a small set of continuations. FP16/BF16, odd dimensions, top-1 and duplicate expert IDs, changed-route graph replay, and the existing grouped GEMM test suite passed.

The original prototype was subsequently checked on [RTX 3080](../../rtx3080/granite-gemv/README.md) and exposed as an opt-in runtime path. The [RTX 4090 runtime follow-up](runtime128/README.md) records longer output comparisons.

[Run 1](run-1/latency.csv) · [Run 2](run-2/latency.csv) · [Run 3](run-3/latency.csv) · [Logit errors](run-3/quality.json) · [GEMV correctness](correctness.log) · [Grouped GEMM regression](grouped-gemm-test.log) · [GPU telemetry](gpu-telemetry.csv)

## Run on RTX 3080

Use the [pinned Granite model and dependency setup](../../../README.md#real-granite-moe-checkpoint-validation). With that setup's `PYTHONPATH` active, run:

```bash
.venv/bin/python -m torch_gpu_optimization.granite.checks.granite_decode_gemv_test
.venv/bin/python -m torch_gpu_optimization.granite.checks.granite_gemv_probe --out results/local/granite-gemv/projection.csv
for run in 1 2 3; do
  .venv/bin/python -u -m torch_gpu_optimization.granite.benchmarks.granite_decode_bench \
    --model results/local/granite-input/model \
    --corpus results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet \
    --out "results/local/granite-gemv/run-$run" --gemv --profile
done
```

The regression comparison checks repeatable decode improvement and the logit-error and argmax metrics against that GPU's own W8A16 baseline. The 4090 measurements do not establish 3080 performance or numerical parity.

[RTX 4090 ordered GEMV long-decode follow-up](long-decode/README.md) validates the current runtime across 64 and 128 cached steps.
