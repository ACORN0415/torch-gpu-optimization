# Single-token W8A16 GEMV through moe_forward on RTX 3080

The experiment used the pinned Granite checkpoint and WikiText input, PyTorch 2.14.1+cu126, and a shared RTX 3080. Four prompts at each length were run with five interleaved timing repeats. Both paths used grouped W8A16 for the first token.

| Prompt tokens | Grouped W8A16 (ms/token) | GEMV (ms/token) | Decode latency reduction |
|---:|---:|---:|---:|
| 128 | 33.80 | 30.69 | 9.2% |
| 512 | 34.64 | 31.82 | 8.1% |
| 2,048 | 34.48 | 31.48 | 8.7% |

All 12 greedy continuations matched for all 12 generated tokens per prompt. Separately, all 144 next-token choices matched on the shared teacher-forced continuation. Maximum relative L2 logit error was 1.479%, and maximum absolute logit error was 0.7070. The multi-token fallback, FP16/BF16 GEMV references, changed-route CUDA Graph replay, grouped GEMM, and W8A8 regression checks passed.

[Timing samples](latency.csv) · [Greedy output](greedy.json) · [Logit comparisons](quality.json) · [Environment](environment.json)

A follow-up on the same 12 prompts extended greedy generation to 64 tokens using `--gemv --greedy --greedy-tokens 64`. All 768 generated tokens matched. [Greedy continuations](greedy64/greedy.json) · [Run settings](greedy64/environment.json)
