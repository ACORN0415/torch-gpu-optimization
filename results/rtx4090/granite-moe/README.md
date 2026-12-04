# Real Granite MoE validation on RTX 4090

This run matches the [RTX 3080 Granite benchmark](../../rtx3080/granite-moe/README.md) at source commit `7811c78`. Both use the pinned Granite 3.0 1B A400M Instruct checkpoint and WikiText-2 raw test revision, Python 3.10, PyTorch 2.14.1+cu126, Triton 3.8.0, and Transformers 5.20.0. The RTX 4090 ran driver 560.28.03 on a shared GPU. Each mode ran in a separate process. The corpus evaluation covers 8,192 teacher-forced tokens. Latency values are medians of five samples after a warm-up. Greedy generation measures 12 new tokens, including prefill, for one prompt.

## Results

All six modes used the same corpus token hash as the RTX 3080 reference and evaluated the same 8,192 positions. The prepared checkpoint was verified against SHA-256 `f7ae1cee56a9ea6c5360437b1c0407f8d84816b2cc75470f4e7e5236fa2a07dc`.

| Mode | Resident model MiB | 512-token prefill ms | Extra peak during 512-token prefill MiB | 12-token generation ms | WikiText perplexity | Greedy matches vs. ordered |
|---|---:|---:|---:|---:|---:|---:|
| Upstream FP16 | 2,545.67 | 19.32 | 60.35 | 107.28 | 20.15208 | 12/12 |
| Ordered FP16 | 2,545.67 | 12.81 | 40.26 | 121.71 | 20.15768 | 12/12 |
| 256-column FP16 | 2,545.67 | 13.98 | 35.26 | 157.53 | 20.15768 | 12/12 |
| Atomic FP16 | 2,545.67 | 11.23 | 34.29 | 124.51 | 20.15693 | 12/12 |
| W8A16 | 1,399.67 | 13.81 | 40.26 | 123.56 | 20.17036 | 12/12 |
| Native W8A8 | 1,399.67 | 12.09 | 38.28 | 133.54 | 20.49400 | 12/12 |

The 256-column path matched all 8,192 ordered next-token argmax choices and saved **5.00 MiB** of peak temporary allocation at 512-token prefill. The measured prefill and generation times increased. W8A16 and W8A8 both reduced resident model allocation by **1,146 MiB** versus ordered FP16.

Against W8A16, W8A8 reduced 512-token prefill from **13.81 to 12.09 ms** on the RTX 4090, while generation took **123.56 to 133.54 ms** and perplexity rose from **20.17036 to 20.49400**. On the RTX 3080, W8A8 was slower in both timing measurements. W8A8 matched 7,682 of the 8,192 teacher-forced ordered next-token choices on RTX 4090. Its 12/12 greedy match applies to this one prompt. The RTX 3080's W8A8 generation matched 8/12.

[Summary CSV](summary.csv) · [Raw mode JSON](.) · [W8A8 kernel correctness log](w8a8-test.log) · [GPU telemetry](gpu-telemetry.csv) · [Reproduce](../../../README.md#real-granite-moe-checkpoint-validation)

[Follow-up first-token and cached-decode analysis](../granite-decode/README.md) compares W8A16, W8A8, and prefill-only W8A8 across multiple prompts.

[RTX 4090 mixed-mask follow-up](mixed-masks/README.md) compares INT8 with the even and ranked half-layer INT4 masks.
