# RTX 4090 ordered W8A16 long cached decode

Three fresh processes ran the twelve pinned Granite/WikiText prompts at source commit `909e773` on a shared RTX 4090. The model, corpus, token hashes, and library versions match the [RTX 3080 long-decode runs](../../../rtx3080/granite-gemv/ordered/long-decode/README.md). Source commits and drivers differ. Tracked sources had no edits during measurement. The provenance marks the checkout dirty because outputs were written inside the worktree.

Each trial timed cached, teacher-forced decode with the same continuation for both modes. Prefill, logits checks, and dispatch checks ran outside the timed region. The benchmark synchronized at 64 and 128 decode steps and reports cumulative time per completed token. Each row is the median of twelve trials per mode.

| Prompt tokens | Cached steps | Grouped (ms/token) | Ordered GEMV (ms/token) | Reduction | Ordered wins |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 9.080 | 7.587 | 16.4% | 12/12 |
| 128 | 128 | 9.113 | 7.622 | 16.4% | 12/12 |
| 512 | 64 | 9.110 | 7.659 | 15.9% | 12/12 |
| 512 | 128 | 9.113 | 7.651 | 16.0% | 12/12 |
| 2,048 | 64 | 9.096 | 7.636 | 16.1% | 12/12 |
| 2,048 | 128 | 9.094 | 7.622 | 16.2% | 12/12 |

Ordered GEMV won all 36 paired trials at each checkpoint. The untimed dispatch audit found 48 ordered projections and zero grouped routes at one decode step per prompt and process. The separate quality check covers one prefill and eleven cached positions per prompt and found zero logit error. The [128-token output comparison](../parity/README.md) covers longer output parity separately. The existing FP16/BF16, odd-dimension, changed-route CUDA Graph, and multi-token fallback test passed.

Use the [pinned Granite setup](../../../../README.md#real-granite-moe-checkpoint-validation). Run `python -m torch_gpu_optimization.granite.benchmarks.granite_decode_bench --compare-ordered --decode-steps 64 128 --repeats 1` in three processes with separate outputs. Add `--reverse-first` to the second process.

[Run 1](run-1/latency.csv) · [Run 2](run-2/latency.csv) · [Run 3](run-3/latency.csv) · [Dispatch audit](run-1/dispatch.json) · [Correctness](correctness.log) · [Telemetry](../../granite-moe/mixed-masks/gpu-telemetry.csv)
