# RTX 3080 ordered single-token W8A16

One process on a shared RTX 3080 compared grouped W8A16, reduction GEMV, and ordered GEMV on the pinned Granite checkpoint and twelve WikiText prompts. Each condition used five interleaved timing repeats. The timed cached portion contains eleven steps. The separate quality checks each cover 128 tokens per prompt. The first position comes from the shared grouped prefill.

| Prompt tokens | Grouped (ms/token) | Reduction (ms/token) | Ordered (ms/token) | Ordered latency reduction |
|---:|---:|---:|---:|---:|
| 128 | 34.81 | 31.93 | 31.76 | 8.8% |
| 512 | 34.47 | 32.33 | 31.66 | 8.1% |
| 2,048 | 34.34 | 31.52 | 31.08 | 9.5% |

Ordered GEMV matched all twelve greedy continuations and had zero measured logit error on all 1,536 teacher-forced positions. Reduction GEMV matched eleven greedy continuations in full and 1,531 of 1,536 teacher-forced argmax choices. The FP16 and BF16 kernel comparisons, dispatch assertions, oversized reduction fallback, multi-token fallback, changed-route CUDA Graph replay, grouped GEMM and W8A8 regression passed.

Use the pinned Granite inputs and dependency setup in the [main README](../../../../README.md#real-granite-moe-checkpoint-validation). Run `python -m torch_gpu_optimization.granite.benchmarks.granite_decode_bench` with `--ordered-gemv --greedy --greedy-tokens 128 --quality-tokens 128`.

[Environment and input hashes](environment.json) · [Latency](latency.csv) · [Greedy continuations](greedy.json) · [Teacher-forced quality](quality.json)

A dispatch audit reran the same 12 prompts with `--ordered-gemv --repeats 1`. For each prompt, an untimed cached step recorded 24 grouped routes for the baseline, 48 reduction GEMV projections for reduction mode, and 48 ordered GEMV projections for ordered mode. Both GEMV modes recorded zero grouped routes. The historical 1,536-position logit comparison includes 12 shared grouped-prefill positions and 1,524 cached decode positions. [Dispatch counts](dispatch-audit/dispatch.json) · [Audit environment](dispatch-audit/environment.json)

[Long cached decode](long-decode/README.md) across three independent processes measured 9.9–11.5% lower latency at the 64- and 128-step checkpoints. Ordered GEMV won 34 of 36 paired trials at each checkpoint.
