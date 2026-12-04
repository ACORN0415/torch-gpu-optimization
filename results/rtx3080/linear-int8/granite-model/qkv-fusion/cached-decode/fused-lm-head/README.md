# BF16 vocabulary projection with a fused scaled store

The baseline uses PyTorch's vocabulary projection followed by the Granite logit scaling operation. The experimental kernel calculates a float32 dot for each vocabulary row, rounds to BF16, applies scaling and writes the final BF16 value. Both paths return all 49,155 logits and share the tied BF16 embedding weights. The fused kernel applies only to a single BF16 row during inference.

The full-model comparison interleaves both paths in one warmed process on the existing optimized Granite stack. Each mode has 18 blocks from three prompts. Each block times 16 predetermined decode tokens following a 512-token prefix.

| Mode | Decode ms/token | Peak allocated MiB | CUDA launches over 16 decode steps |
|---|---:|---:|---:|
| PyTorch projection and scaling | 18.62 | 2510.48 | 4,864 |
| Triton fused scaled projection | 18.95 | 2510.48 | 4,848 |

The fused path removed one launch per token. The pooled model median was 1.8% slower, and the ranking varied between prompts. On the resident checkpoint weight matrix, graph medians were 146.99 µs for PyTorch, and 143.83, 144.42 and 147.96 µs for tiles of four, eight, and sixteen rows, respectively. Eager medians were 154.98 µs for PyTorch and 151.43, 151.85 and 154.93 µs for the same tiles. Model timing used the eight-row tile. These results do not support changing the default.

The per-position next-token argmax matched for all 51 checks. Four BF16 vectors matched bitwise. The maximum absolute difference was 0.0625 and maximum relative L2 was 0.00945%. These measurements do not cover free-running generation or sampling quality.

Use `--paired-experts --paired-lm-head` with the optimized Granite decode flags including `--fuse-router-projection`. In independent profiling use `--fuse-lm-head` for the candidate. The direct checks and standalone tied-weight sweep are available in `granite_lm_head_check.py` and `granite_lm_head_tile_bench.py`.
