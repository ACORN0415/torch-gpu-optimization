# RTX 4090 GEMV divergence replay and accumulation comparison

The experiment uses the pinned Granite and WikiText inputs, shared RTX 4090, and twelve prompts from the [runtime follow-up](../runtime128/README.md). Each divergence replay feeds the same saved prefix tokens to both methods. It clones either a grouped W8A16 or reduction GEMV cache before feeding the same final token to each method, separating the cache history from the current projection.

| Generated token | Corpus offset | Grouped cache, grouped / reduction GEMV winner | GEMV cache, grouped / reduction GEMV winner |
|---:|---:|---:|---:|
| 31 | 12,288 | 7680 / 477 | 477 / 477 |
| 106 | 4,096 | 5964 / 5964 | 5964 / 47380 |

At token 31 on the grouped cache, the grouped winner led candidate 477 by 0.0078125 logit units. Reduction GEMV flipped the ranking on that same cache. At token 106 on the GEMV cache, the grouped top candidates tied, and reduction GEMV selected 47380. On the grouped cache both selected 5964. The routing and activations were held fixed for a separate layer-zero projection comparison. The reduction changed 19 gate/up and 24 down outputs at token 31, and 17 gate/up and 10 down outputs at token 106. Down was measured with the same grouped gate/up output. The first expert block had output differences on both steps.

The new `single_token_gemv="ordered"` path reuses the grouped Tensor Core accumulation and projection epilogue on a 16-row tile. It directly schedules the active assignments without sorting them or launching tiles for inactive experts. It matched the grouped logits on all four cache/step replay combinations. Existing boolean modes retain their behavior.

## Runtime and output results

The benchmark interleaves the three modes with five repeats per prompt. Both single-token variants use normal grouped W8A16 for prefill.

| Prompt length | Grouped W8A16 | Reduction GEMV | Ordered GEMV |
|---:|---:|---:|---:|
| 128 | 9.123 ms/token | 7.817 ms/token | 7.698 ms/token |
| 512 | 9.169 ms/token | 7.839 ms/token | 7.769 ms/token |
| 2,048 | 9.209 ms/token | 7.877 ms/token | 7.780 ms/token |

Ordered GEMV reduced cached decode by approximately **15%** versus grouped W8A16 and won all twelve paired prompt medians. All **12/12 free-running 128-token continuations** matched, including both original divergence prompts. The reduction kernel matched **10/12**. On the teacher-forced comparison, ordered GEMV matched the grouped logits bitwise at all **1,536 positions**, with zero maximum absolute logit error in this run. The tested sample covers one model and device. FP16/BF16, odd dimensions, CUDA Graph route changes, multi-token fallback, and W8A8 regression checks passed on RTX 4090.

[Cache replay](divergence.json) · [Latency](latency.csv) · [Greedy outputs](greedy.json) · [Teacher-forced quality](quality.json) · [Projection probe](projection.csv) · [Correctness](correctness.log)

## Reproduce

Use the pinned [Granite setup](../../../../README.md#real-granite-moe-checkpoint-validation) and its dependency `PYTHONPATH`.

```bash
inputs=results/local/granite-input
out=results/local/granite-gemv/parity
.venv/bin/python -m torch_gpu_optimization.granite.checks.granite_gemv_divergence \
    --model "$inputs/model" \
    --corpus "$inputs/wikitext-2-raw-v1/test-00000-of-00001.parquet" \
    --reference results/rtx4090/granite-gemv/runtime128/greedy.json \
    --out "$out/divergence.json"
.venv/bin/python -u -m torch_gpu_optimization.granite.benchmarks.granite_decode_bench \
    --model "$inputs/model" \
    --corpus "$inputs/wikitext-2-raw-v1/test-00000-of-00001.parquet" \
    --out "$out" --ordered-gemv --greedy --greedy-tokens 128 --quality-tokens 128
.venv/bin/python -m torch_gpu_optimization.granite.checks.granite_decode_gemv_test
.venv/bin/python -m torch_gpu_optimization.moe.checks.moe_w8a8_test
```
