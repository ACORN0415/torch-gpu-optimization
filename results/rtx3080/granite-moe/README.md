# Real Granite MoE validation on RTX 3080

The run used source commit `7811c78`, the pinned IBM Granite 3.0 1B A400M Instruct checkpoint and WikiText-2 raw test revision, Python 3.10, PyTorch 2.14.1+cu126, Triton 3.8.0, Transformers 5.20.0, and driver 610.88. All modes used the same corpus token hash. The GPU was shared. Each latency entry is the median of five measurements after a warm-up.

| Mode | Resident model MiB | 512-token prefill ms | Extra peak during 512-token prefill MiB | 12-token generation ms | WikiText perplexity | Greedy matches vs. ordered |
|---|---:|---:|---:|---:|---:|---:|
| Upstream FP16 | 2,545.67 | 73.65 | 60.35 | 455.42 | 20.14879 | 12/12 |
| Ordered FP16 | 2,545.67 | 37.30 | 40.26 | 480.71 | 20.15619 | 12/12 |
| 256-column FP16 | 2,545.67 | 45.55 | 35.26 | 543.72 | 20.15619 | 12/12 |
| Atomic FP16 | 2,545.67 | 42.05 | 34.29 | 469.28 | 20.15377 | 12/12 |
| W8A16 | 1,399.67 | 38.94 | 40.26 | 431.68 | 20.18080 | 12/12 |
| Native W8A8 | 1,399.67 | 41.54 | 38.28 | 544.38 | 20.50379 | 8/12 |

The 256-column path produced the same next-token argmax at all 8,192 teacher-forced positions as the full ordered path. It saved 5.00 MiB at 512-token prefill with additional wall time. W8A16 reduced resident model allocation by 1,146 MiB. W8A8 used signed INT8 Tensor Core dot products with INT32 accumulation and per-activation-row scales, but was slower and had higher perplexity than W8A16 in this run. This measurement uses a fixed 8,192-token excerpt and one greedy generation prompt.

[Summary CSV](summary.csv) · [Reproduction commands](../../../README.md#real-granite-moe-checkpoint-validation)
