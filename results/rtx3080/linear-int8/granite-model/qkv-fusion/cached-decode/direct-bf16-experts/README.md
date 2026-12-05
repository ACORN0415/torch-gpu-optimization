# Direct BF16 expert reads on RTX 3080

Granite routes one BF16 row to eight experts per layer. The batched Transformers implementation gathers the selected gate/up and down weight matrices before the respective batched matrix multiplies. The indexed Triton path uses the same resident BF16 weights and routing, and reads selected matrices directly through GPU expert IDs. It uses the original gate and the same BF16 routing-weight multiplication followed by a sum. The benchmark keeps grouped Transformers prefill and uses the previously tested INT8 attention and interlayer decode configuration.

The primary comparison uses one warmed model with three decode paths interleaved in all six permutations for each of three WikiText prefixes. Each observation times 16 fixed tokens after a 512-token prompt. The table gives medians of 18 synchronized blocks per path. The grouped expert backend is the pre-existing default from the experiment; the matched arithmetic reference for the candidate is batched experts.

| Expert path | Decode ms/token | Decode allocator peak MiB |
|---|---:|---:|
| Transformers grouped_mm | 40.11 | 2510.47 |
| Transformers batched_mm | 25.75 | 2533.97 |
| Direct BF16 expert reads | 23.48 | 2510.47 |

Direct indexed loads reduced latency by 8.8% and peak allocated memory by 23.51 MiB versus batched_mm. Each prompt had a lower median. The larger improvement versus grouped_mm includes the change in backend and arithmetic. The separately launched runs in opposite orders show time variation and are provided independently from the interleaved comparison.

The direct path matched batched_mm bitwise at all 51 recorded logits positions, including prefill and all decode steps. Relative to batched_mm, grouped_mm had identical bits at three positions and the same next-token argmax at 50 of 51 positions. This is forced-token inference; it does not measure free-running quality.

Nsight Systems recorded 768 indexed projections across the 16-token decode block (two projections per layer per step). Total CUDA calls fell from 9,472 in batched_mm to 8,320 in direct expert mode. Captures were made separately from unprofiled timing. The direct path is an opt-in inference specialization for single BF16 rows and the pinned Granite expert layout.

Run `python -m torch_gpu_optimization.granite.benchmarks.granite_qkv_decode_bench --mode fused --layouts dynamic --prefixes 512 --check-steps 16 --fuse-projection --fuse-rope --fuse-rms-norm --fuse-residual-norm --interlayer fused --expert-backend batched_mm --direct-experts --paired-experts` with the pinned Granite checkpoint and WikiText corpus.

[Fused expert gate/up and BF16 SwiGLU on the direct path](fused-swiglu/)

[Routing-weight multiplication fused into the down projection](fused-down-weight/)

[Expert sum fused with interlayer residual and RMSNorm](fused-sum-norm/)

[Single-token router selection and softmax fusion](fused-router/)
