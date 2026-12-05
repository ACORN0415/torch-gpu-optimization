# Router projection fused into expert selection

Both modes run the same Granite INT8-attention decoder, direct BF16 experts, fused SwiGLU, weighted down projection, expert sum and interlayer norm. The baseline projects the BF16 router scores with PyTorch and then runs the custom top-k/softmax kernel. The candidate computes FP32 dot reductions, rounds the scores to BF16, and runs the same ranking and normalization inside one kernel. Both modes use a lower-ID tie break. The fused launch assumes finite BF16 inputs and is limited to 64 experts and a 2,048-feature row. Supported CUDA BF16 inputs outside the fused shape or layout use the two-stage route.

Each mode has 18 interleaved blocks in one warmed process across three 512-token WikiText prompts. A block executes 16 forced decode tokens. Reported medians divide synchronized block time by 16. Prefill uses the same upstream path.

| Router path | Median ms/token | Decode peak MiB | CUDA launches per 16-token trace |
|---|---:|---:|---:|
| Separate BF16 projection, fused selection and softmax | 19.88 | 2510.48 | 5,248 |
| Fused projection, selection and softmax | 18.57 | 2510.48 | 4,864 |

The paired latency reduction was 6.6%. Nsight recorded 384 fused router projections over 16 decode steps and one fewer CUDA launch per layer per step. The PyTorch allocator peak remained the same.

All 51 measured BF16 logits positions matched bitwise. On 1,152 real reference call inputs, the two paths returned identical expert IDs in order and identical BF16 probabilities, including nine cutoff ties. Direct checks covered odd dimensions, the pinned dimensions and the maximum fused tile. Different FP32 dot-reduction orders could alter other BF16 scores near a ranking boundary. The fused route remains opt-in.

Use the parent benchmark with `--fuse-expert-router --paired-experts --paired-router-projection`, or add `--fuse-router-projection` to the corresponding standalone profile. The untimed expert selection probe uses `python -m torch_gpu_optimization.granite.checks.granite_router_model_check --projection` with the pinned checkpoint and corpus.
