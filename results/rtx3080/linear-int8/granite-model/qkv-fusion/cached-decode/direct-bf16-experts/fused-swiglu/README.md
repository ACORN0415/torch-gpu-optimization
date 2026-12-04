# Fused BF16 expert SwiGLU on RTX 3080

Both paths read the same resident BF16 expert weights by GPU expert IDs. The baseline materializes the gate and up projections before the separate SiLU and multiplication kernels. The candidate computes both dot products in one tile and applies SwiGLU before writing the intermediate rows. It rounds the gate and up projections and the SiLU output to BF16 at the same points as the reference. The remaining down projection, routing-weight multiply and expert sum are shared. Checkpoints with other activation functions use separate projection and gating.

Timing interleaves the two paths in one warmed Granite process, alternating order three times in each direction for each of three WikiText prompts. Each block decodes 16 forced tokens after a 512-token prefix. Times are synchronized block duration divided by 16, with 18 blocks per path.

| Direct expert path | Decode ms/token | Decode peak MiB | CUDA launches over 16 decode steps |
|---|---:|---:|---:|
| Separate gate activation | 23.96 | 2510.47 | 8,320 |
| Fused SwiGLU | 22.27 | 2510.47 | 7,552 |

The latency median improved by 7.1%. It improved at all three tested offsets. Nsight Systems recorded 768 fewer CUDA launches, two per layer per token over 24 layers and 16 decode steps. Peak uses PyTorch allocated memory.

All 51 BF16 logits comparisons matched bitwise, spanning three prefills and all 16 decode steps per prompt. A direct test also verified odd widths, Granite's 1024 × 512 dimensions, and fallback to a non-SiLU activation. This establishes agreement for the tested cases on RTX 3080.

Run the pinned Granite expert decode benchmark as in the parent report, adding `--paired-gate` alongside `--paired-experts` to compare the gate paths. Standalone profiling uses `--fuse-expert-gate` with `--direct-experts`.
