# RTX 4090 Granite mixed INT4 gate/up masks

The run uses source commit `909e773`, the pinned Granite checkpoint and WikiText inputs, and the same masks and 8,192 held-out targets (offset 45,056) as the [RTX 3080 confirmation](../../../rtx3080/granite-moe/mixed-weights/layer-sensitivity/README.md). Model and corpus file hashes, token hashes, and library versions match. The source revisions and drivers differ. The provenance marks the checkout dirty because the benchmark wrote its output directories inside the worktree. Tracked sources had no changes. The RTX 4090 was shared. Down projections remain INT8. Each mixed mask packs group-64 INT4 gate/up weights in exactly 12 layers.

| Plan | Resident MiB | 512-token prefill ms | Held-out perplexity | Argmax matches vs. INT8 | Greedy positions vs. INT8 |
|---|---:|---:|---:|---:|---:|
| All INT8 | 1,400.01 | 10.82 | 16.79433 | 8,192/8,192 | 384/384 |
| Even indices | 1,230.51 | 15.58 | 16.78398 | 7,394/8,192 | 149/384 |
| Ranked 12 | 1,230.51 | 13.45 | 16.78221 | 7,480/8,192 | 182/384 |

Both masks save **169.50 MiB** of resident model allocation and have similar perplexity to INT8 on this window. Prefill latency is the median of five samples in one process per plan. Neither mask fully matched all 64 free-running tokens on any of the six prompts, mirroring the RTX 3080 observation. The first divergence was at generated token 3, on the 128-token prompt at offset 4,096, for both masks. The ranked mask matched more positions in this run. The masks are an explicit memory/quality tradeoff.

[All INT8](int8.json) · [Even mask](even.json) · [Ranked mask](ranked.json) · [Per-token argmax](argmax.csv) · [Shared GPU telemetry](gpu-telemetry.csv)

## Reproduce

Use the [pinned Granite setup](../../../../README.md#real-granite-moe-checkpoint-validation) at `909e773`. Run `python -m torch_gpu_optimization.granite.benchmarks.granite_model_bench` in a fresh process per row with `--eval-offset 45056 --eval-chunks 64 --repeats 5 --long-greedy 64` and separate output files. Use `--mode int8` for the control and `--mode int4-up --int4-group 64 --int4-layers` followed by one of these masks.

- Even indices: `0 2 4 6 8 10 12 14 16 18 20 22`
- Ranked: `3 4 6 8 10 12 13 14 15 16 18 20`
