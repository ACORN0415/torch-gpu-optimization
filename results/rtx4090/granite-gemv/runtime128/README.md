# RTX 4090 runtime GEMV and 128-token output comparison

This run validates the merged `single_token_gemv=True` runtime path at source commit `2d802af`. It uses the same pinned Granite checkpoint, WikiText token hash, twelve prompts, and 128-token continuation lengths as the RTX 3080 long-output runs. The RTX 4090 used driver 560.28.03 and shared the device with other workloads.

## Cached decode

The latency measurement uses the benchmark's regular 11 cached decode steps and five interleaved repeats per prompt. The 128-token evaluations below are separate from latency timing.

| Prompt tokens | Grouped W8A16 (ms/token) | GEMV (ms/token) | Reduction |
|---:|---:|---:|---:|
| 128 | 9.430 | 7.970 | 15.5% |
| 512 | 9.574 | 8.144 | 14.9% |
| 2,048 | 9.439 | 8.038 | 14.8% |

GEMV led at every prompt median. The FP16/BF16 GEMV, changed-route CUDA Graph, multi-token fallback, and W8A8 regression tests passed.

## Output differences

- With 128 free-running greedy tokens per prompt, **10/12** continuations matched in full and **1,418/1,536** generated positions matched. Both divergences were on 2,048-token prompts. The first differing generated token was **106** at corpus offset **4,096**, matching the recorded RTX 3080 divergence point, and **31** at offset **12,288**.
- With the same 128 reference continuation tokens fed to both modes, **1,533/1,536** next-token argmax choices matched. Mean NLL was **2.08896** for grouped W8A16 and **2.08829** for GEMV. Maximum relative L2 logit error was **1.599%** and maximum absolute logit error was **2.18457**.

The speed improvement supports the existing opt-in for deployments that accept numerical differences. The free-running result supports keeping grouped W8A16 as the default when generation parity matters.

[Latency samples](latency.csv) · [Greedy outputs](greedy.json) · [Fixed-continuation quality](quality.json) · [Environment](environment.json) · [RTX 3080 validation](../../../rtx3080/granite-gemv/README.md)

## Reproduce

Use the pinned [Granite setup](../../../../README.md#real-granite-moe-checkpoint-validation) and its dependency `PYTHONPATH`.

```bash
.venv/bin/python -u -m torch_gpu_optimization.granite.benchmarks.granite_decode_bench \
    --model results/local/granite-input/model \
    --corpus results/local/granite-input/wikitext-2-raw-v1/test-00000-of-00001.parquet \
    --out results/local/granite-gemv/runtime128 --gemv --greedy --greedy-tokens 128 --quality-tokens 128
.venv/bin/python -m torch_gpu_optimization.granite.checks.granite_decode_gemv_test
.venv/bin/python -m torch_gpu_optimization.moe.checks.moe_w8a8_test
```
