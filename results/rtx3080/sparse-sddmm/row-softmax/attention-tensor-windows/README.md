# Tensor Core CSR attention on compact row windows

[한국어](README.ko.md)

A static plan selects disjoint windows of 16 CSR rows with at least 128 edges and at most 32 unique keys. A per-row bitmap records which keys are present. One Triton kernel performs the QK Tensor Core product, masked FP32 softmax and two BF16 Tensor Core products with V. The second probability term represents the BF16 rounding residual. Other rows use the existing packed SIMT attention kernel. The plan uses row-window compaction and bitmaps inspired by [Fused3S](https://arxiv.org/html/2505.08098v1).

The packed control runs all rows with the same SIMT warp count, packing policy and V tile as the hybrid remainder. It fuses empty-row fill. The mixed hybrid zero-initializes the output for the remainder and overwrites the Tensor Core rows in a second kernel. Both use BF16 Q/K/V at width 64 and return FP32. The clustered fixture gives every 16-row window 32 local keys and 16 edges per row. The mixed fixture replaces half of those windows with scattered keys.

RTX 3080 pooled medians over 36 batches per method and clock in three processes. Each batch averages 12 calls. Timing columns are hybrid / packed SIMT in µs. Plan preparation is timed separately and includes the CPU plan and GPU transfer.

| Input | Tensor Core windows | Edges covered | Graph | Eager | Hybrid plan bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clustered synthetic | 256 | 65,536 / 65,536 | 11.43 / 16.51 | 62.41 / 89.55 | 66,564 |
| Mixed synthetic | 128 | 32,768 / 65,536 | 18.48 / 17.36 | 160.58 / 88.02 | 180,740 |
| email-Eu-core | 0 | 0 / 25,571 | 31.19 / 30.42 | 133.59 / 104.38 | 109,780 |

The clustered path reduced Graph latency by 30.8% against packed SIMT and was faster in all three processes. Its plan took 7.6–8.3 ms to build and upload. The mixed path lost all three Graph comparisons. Both email paths were unusually slow in phase 1. The email hybrid result measures the SIMT fallback with its separate zero initialization. Warmed incremental allocation was equal for the compared methods on each input, excluding the prepared plan.

The maximum hybrid absolute error against the FP64-based reference was 1.46e-5. The replay check covered an empty tiled row, bitmap bit 31, an untiled trailing row and odd QK/V widths. The planner also rejected int32 offsets crafted to overflow a subtraction-based validation.

Nsight Systems captured 32 clustered phase-7 Graph replays. Each path used one kernel, with medians of 4.29 µs for the Tensor Core kernel and 12.47 µs for packed SIMT. Triton PTX for the Tensor Core kernel included `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. [Kernel summaries](profile/)

```bash
python -c 'import torch; from torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench import check_attention_windows; torch.manual_seed(334); check_attention_windows()'
for phase in 1 2 3; do
  for fixture in clustered mixed; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-fixture "$fixture" --value-dtype bf16 \
      --phase "$phase" --out "results/local/attention-tensor-windows-packed/$fixture-$phase"
  done
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-windows --value-dtype bf16 \
    --matrix results/local/spmm-matrices/email-Eu-core.txt.gz --phase "$phase" \
    --out "results/local/attention-tensor-windows-packed/email-$phase"
done
```

[Selective zero fill for the SIMT remainder](selective-fill/)

[One-grid Tensor Core and SIMT dispatch](one-grid/)

[Fixed-size Tensor Core coverage sweep](coverage/)

[64- and 128-key tiles on public CSR masks](wide-key-tiles/)

[Adaptive key tile groups](variable-key-tiles/)

[Edge minimum sweep on public CSR masks](density-threshold/)

[Selective reverse indexing during CPU plan preparation](preparation/)

[Int16 window key IDs and measured plan reuse](compact-key-ids/)

[Packed and queued plan transfers](packed-upload/)

[Persistent plan cache and reuse](plan-cache/)

[Direct BF16 output for hybrid attention](bf16-output/)

[QK feature tiles in Tensor Core windows](qk-feature-tiles/)

[Mask only the partial QK tile in Tensor Core windows](qk-tail-peel/README.md)

[High-degree CTA placement in mixed attention](grid-order/) · [한국어](grid-order/README.ko.md)
