# Held-out RTX 3080 Granite prefill prompts

Three fresh processes tested four new WikiText offsets at 384, 512, and 640 prompt tokens. Five repeats per condition used rotation across the grouped default, the opt-in auto control, and symmetric and independent projection tiles. The entire first-token prefill through logits was timed.

At 512 tokens, fixed tile 9's median paired gain fell from 2.65% in the [initial sweep](../README.md) to 0.63%; one of three process medians regressed. At 640 tokens, applying tile 9 only to gate/up gave a median paired reduction of 4.45% across 12 prompt/process pairs, won 10 pairs, and improved the per-process medians by 0.63%, 5.20%, and 5.01%. Both fixed tiles 8 and 9 also improved the three per-process medians at 640. No candidate improved all three medians at 384 or 512. All candidates matched the first-token logits in this sample.

[Run 1](real-1/latency.csv) · [Run 2](real-2/latency.csv) · [Run 3](real-3/latency.csv)
