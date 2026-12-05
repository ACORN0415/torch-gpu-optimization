# Granite W8A8 decode investigation on RTX 4090

Experiment source base `7f22fb6`. The benchmark uses the [same pinned Granite checkpoint, WikiText corpus, and library environment](../granite-moe/README.md) as PR #6. The RTX 4090 ran driver 560.28.03 with other workloads sharing the GPU.

Four WikiText prompt offsets (0, 4,096, 8,192, 12,288) were each evaluated at lengths 128, 512, and 2,048. The same quantized weights were reused across modes. First-token time includes the synchronized forward, cache construction, and first argmax, with inputs already on the device. Decode time measures 11 subsequent cached forward-and-argmax steps, divided by 11. Each mode sees the same teacher-forced continuation. That holds token inputs fixed even when the model's predictions differ. Each prompt and mode was warmed before timing, with rotating method order, five samples per prompt, and three separate processes.

The measured modes are W8A16 throughout, W8A8 throughout, and W8A8 for prefill followed by W8A16 for decode. The last mode tests whether avoiding the decode activation quantization can recover the latency without discarding a potential prefill benefit.

## Latency

Each cell is the median of 60 measurements per prompt length and mode (four prompts × five repeats × three processes).

| Prompt tokens | W8A16 first / decode (ms) | W8A8 first / decode (ms) | W8A8 prefill + W8A16 decode first / decode (ms) |
|---:|---:|---:|---:|
| 128 | 10.866 / 9.136 | 11.940 / 10.141 | 11.952 / 9.150 |
| 512 | 11.103 / 9.133 | 12.241 / 10.158 | 12.193 / 9.132 |
| 2,048 | 22.321 / 9.145 | 25.653 / 10.169 | 25.657 / 9.123 |

W8A8 decode was slower than W8A16 in all 36 paired prompt/process medians. The prefill-only hybrid recovered decode latency to within 0.03 ms/token of W8A16 at all three lengths, but first-token latency remained higher on all three pooled lengths. Its first-token median beat W8A16 in only one of the 36 paired prompt/process comparisons. In particular, the 512-token prefill advantage in PR #6 did not repeat with these interleaved first-token measurements.

## Decode cost

The table uses the third process's capture and reports summed kernel duration per decoded token. It shows two grouped projections per layer in both modes and two additional activation quantizations per layer in W8A8. The first two profiles gave the same direction and nearly identical kernel durations.

| Kernel family | Calls per token (W8A16 / W8A8) | W8A16 GPU ms/token | W8A8 GPU ms/token |
|---|---:|---:|---:|
| Grouped expert GEMM | 48 / 48 | 1.262 | 0.834 |
| Dynamic activation quantization | 0 / 48 | 0 | 0.171 |
| Sum of these two families | 48 / 96 | 1.262 | 1.005 |

The W8A8 GEMMs themselves were faster and the two GPU kernel families together still took less GPU time. CPU profiling showed **1.638 ms/token** in the 48 quantization call scopes, including tensor allocation and Triton dispatch. These are instrumented CPU durations, and CPU and GPU work may overlap. They cannot be added to GPU times or used to assign the entire wall-time gap. Together with the hybrid experiment, the profile identifies the extra dynamic quantization and dispatch path as the overhead to avoid for this eager, batch-one workload.

## Quality and adoption

Across 144 teacher-forced continuation positions, full W8A8 matched W8A16's top choice at **137/144** positions, and the hybrid at **136/144**. Mean continuation NLL was 2.20659 for W8A16, 2.19264 for W8A8, and 2.19524 for the hybrid, with identical values across the three processes. This small sample is not a full quality evaluation. On the earlier 8,192-token evaluation, full W8A8 had higher perplexity than W8A16 (20.49400 vs. 20.17036).

Keep W8A16 as the deployment baseline for the tested settings. The hybrid removed the measured decode overhead but did not establish a repeatable prefill benefit. No runtime dispatch change qualifies for adoption, so an RTX 3080 regression run is unnecessary for this benchmark-only change.

[Latency run 1](latency.csv) · [Run 2](run-2/latency.csv) · [Run 3](run-3/latency.csv) · [Quality outputs](quality.json) · [W8A16 kernel profile](run-3/int8-kernels.csv) · [W8A8 kernel profile](run-3/w8a8-kernels.csv) · [Host quantization profile](run-3/w8a8-quant-host.json)


## Reproduce

Using the [pinned Granite setup](../../../README.md#real-granite-moe-checkpoint-validation) and its dependency `PYTHONPATH`:

```bash
.venv/bin/python -u -m torch_gpu_optimization.granite.benchmarks.granite_decode_bench \
  --model results/local/granite-input/model \
  --corpus results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet \
  --out results/local/granite-decode/run-1 --profile
```

Repeat with fresh processes and separate output directories. Profiling is done separately from the latency measurements. The profiler measures four subsequent decode tokens per 512-token prompt after a warm-up decode step.
