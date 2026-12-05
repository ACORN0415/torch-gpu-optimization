# RTX 3080 W8A16 Granite prefill tiles

The initial sweep compares the grouped default, the existing opt-in policy, and five fixed projection tiles using the same tile for gate/up and down. The synthetic run tests balanced and skewed routing for 128, 512, and 2,048 tokens on the existing policy shape (32 experts, H=512, F=1,024, top-4) and the Granite shape (32 experts, H=1,024, F=512, top-8). It uses interleaved CUDA Graph batches. The three Granite processes time full prefill through the first-token logits, using four WikiText prompts per length and five interleaved samples per condition on a shared RTX 3080.

The existing policy selects tiles only for its original shape and gives substantial synthetic benefits at 128 and 512 tokens there. It falls back to default on Granite. For Granite at 512 tokens, fixed tiles 8 and 9 achieved median paired wall-time reductions of 2.23% and 2.65%; only tile 9's per-process median improved in all three processes (1.07%, 0.19%, 7.71%). The best candidate at 128 or 2,048 tokens did not improve the pooled median paired trial. The default and auto controls also drifted despite using the same configuration on Granite. All 36 first-token choices per candidate matched the default, with zero recorded logit error.

[synthetic data](synthetic.csv) · [Granite run 1](real-1/latency.csv) · [Granite run 2](real-2/latency.csv) · [Granite run 3](real-3/latency.csv)

## Follow-up and policy decision

On [held-out prompts](held-out/README.md) at 512 tokens, tile 9's median paired benefit shrank to 0.63% and one process regressed. Gate/up-only tile 9 looked promising at 640 tokens. On another set of prompts at 576, 640, and 704 tokens, fixed tile 8 gave median paired reductions of 2.88%, 3.05%, and 2.76%, with gains in each process. Gate/up-only tile 9 did not improve all three processes at 576 or 640. [Fixed-tile confirmation](focus/real-1/latency.csv)

The same fixed tile was then tested through the actual automatic policy with three fresh processes and another set of prompts. Its median paired wall latency changed by **+2.76%, +0.50%, and −1.64%** at 576, 640, and 704 tokens respectively (positive means slower). Narrowing the rule to 704 tokens and testing four more prompts with seven interleaved repeats produced a **1.68% regression** at 704, with one win out of four. Explicitly supplying the same tile gave a **2.17% reduction** in that run, with three wins. The auto fallback controls at 703 and 705 tokens, which ran the same tile as the default, also showed timing variation. The results do not establish a repeatable wall-latency gain from automatic selection on Granite. The experimental rule was removed and the original opt-in policy retained.

All first-token logits matched throughout these Granite comparisons. GPU checks confirmed both projections selected the expected tile, adjacent lengths fell back, and balanced and skewed inputs matched explicit selection. Grouped GEMM, W8A8, and single-token GEMV regression tests passed.

[Automatic-policy trials](auto/real-1/latency.csv) · [Final boundary trial](final/latency.csv) · [Final logits](final/quality.csv)

## Reproduce

Use the [pinned checkpoint and corpus setup](../../../../README.md#real-granite-moe-checkpoint-validation). Run `python -m torch_gpu_optimization.granite.benchmarks.granite_prefill_tiles_bench --stage synthetic --out <directory>` for the synthetic comparison. Use `--stage real --model <model-directory> --corpus <parquet> --out <directory>` for Granite. Each run's environment JSON records lengths, offsets, candidates, repeat count, rotation phase, and source commit. The automatic-policy trials used experimental commits that are identified in their respective environment files.
