# RTX 3080 ordered W8A16 long cached decode

Three independent processes ran the same 12 pinned Granite and WikiText prompts, four at each prompt length, on a shared RTX 3080. Each process measured one paired trial per prompt, alternating the mode order between prompts and reversing the initial order in process 2. Grouped W8A16 and ordered GEMV received the same teacher-forced continuation. Prefill and the dispatch and logit checks ran outside the timed decode interval. Each trial synchronized at steps 64 and 128 and reported cumulative wall time divided by completed steps.

| Prompt tokens | Cached steps | Grouped (ms/token) | Ordered (ms/token) | Reduction | Ordered wins |
|---:|---:|---:|---:|---:|---:|
| 128 | 64 | 34.59 | 31.18 | 9.9% | 12/12 |
| 128 | 128 | 34.49 | 30.84 | 10.6% | 11/12 |
| 512 | 64 | 34.77 | 30.78 | 11.5% | 11/12 |
| 512 | 128 | 34.55 | 30.98 | 10.3% | 12/12 |
| 2,048 | 64 | 35.42 | 31.64 | 10.7% | 11/12 |
| 2,048 | 128 | 35.41 | 31.83 | 10.1% | 11/12 |

Table values are pooled medians across the 12 samples per mode and row. Ordered won 34 of 36 pairs at each checkpoint. At step 128, the median paired latency reduction by process was 11.0%, 9.8%, and 8.3%.

An untimed cached step per prompt confirmed 48 ordered projections and zero grouped routes. A separate 12-position check, including one common prefill position and 11 cached decode positions, measured zero logit error throughout. The [previous 128-token evaluation](../README.md) covers longer output parity. The long timed runs establish single-token Granite performance with the tested software and GPU. Ordered remains opt-in.

Use the pinned [Granite setup](../../../../../README.md#real-granite-moe-checkpoint-validation). Run `python -m torch_gpu_optimization.granite.benchmarks.granite_decode_bench --compare-ordered --decode-steps 64 128 --repeats 1` in three fresh processes, each with its own output directory. Add `--reverse-first` to the second process.

[Run 1 latency](run-1/latency.csv) · [Run 2 latency](run-2/latency.csv) · [Run 3 latency](run-3/latency.csv)
