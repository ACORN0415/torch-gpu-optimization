# Granite expert sum fused with residual and RMSNorm

Both paths use indexed BF16 expert loads, fused gate/up SwiGLU, and BF16 routing weights applied within the down projection. The control separately sums the weighted expert rows before the interlayer residual and next RMSNorm. The candidate passes the weighted rows to the residual/norm kernel and sums in FP32 there. The sum is rounded to BF16 before residual scaling, preserving operator boundaries. The dedicated kernel handles at most 16 experts and width up to 2,048. Other widths or layouts take the materialized sum path.

Both modes are interleaved in one process over three held-out WikiText prefixes, with six 16-token blocks per prefix and mode. Times are synchronized decode block duration divided by 16 after a 512-token prefill. Prefill remains the original model path.

| Expert path | Median ms/token | Decode peak MiB | CUDA launches per 16-token trace |
|---|---:|---:|---:|
| Separate expert sum | 21.81 | 2510.47 | 7,168 |
| Sum fused with residual and RMSNorm | 20.60 | 2510.48 | 6,784 |

Median latency fell by 5.6%. Nsight Systems showed 384 fewer reduction launches, one per layer per decode step. RMSNorm launch counts were unchanged at 784. The PyTorch allocator peak rose by 14 KiB in this measurement.

All 51 BF16 logits comparisons matched bitwise on the pinned checkpoint and held-out tokens. Direct tests also matched on random inputs including odd shapes. Large opposing values with small residual terms produced differences for eight and 16 expert rows because FP32 addition can round differently depending on reduction order. The scope is an opt-in decode experiment with no general equivalence claim.

Use the direct expert benchmark from the parent report with `--fuse-expert-gate --fuse-expert-down-weight --paired-experts --paired-sum`, including `--interlayer fused`. For standalone comparison, add `--fuse-expert-sum` to the same fused-down profile configuration. Run `python -m torch_gpu_optimization.granite.checks.granite_expert_sum_check` for the direct and cancellation checks.
