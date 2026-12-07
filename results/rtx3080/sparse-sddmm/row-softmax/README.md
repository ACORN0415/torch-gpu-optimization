# Fuse sampled dot products and CSR row softmax on RTX 3080

The prototype computes scaled sampled QK scores followed by stable row softmax in one CUDA program per query row. It writes FP32 probabilities directly in CSR order. Neither a value matrix nor the final SpMM stage is part of this benchmark. Fusion is motivated by [Fused3S](https://arxiv.org/abs/2505.08098) and the [AutoSAGE CSR attention pipeline](https://arxiv.org/abs/2511.17594). This implementation uses SIMT on the first two stages.

The controls materialize FP32 scores using the tuned edge SIMT kernel or the row-reuse CSR kernel, then run the same stable softmax calculation in a separate launch. All paths use identical BF16 inputs, width 64, scale 1/√64 and FP32 output. The masks come from the [public matrix study](../reordered-tiles/) and its mixed-density synthetic follow-up.

Three processes contributed 18 samples per method and clock. Pooled medians are in µs. Graph uses CUDA events and eager synchronized elapsed time. The peak columns report median incremental PyTorch CUDA allocation per warmed eager call in MiB, including the result and any FP32 score tensor. Inputs, pre-existing row metadata, allocator reserve, CUDA Graph pools, and allocations outside the PyTorch allocator are excluded.

| Matrix | Mode | Graph | Eager | Peak tensor allocation (MiB) |
|---|---|---:|---:|---:|
| synthetic | edge-then-softmax | 16.60 | 115.02 | 0.234 |
| synthetic | csr-then-softmax | 16.89 | 109.17 | 0.234 |
| synthetic | fused | 16.00 | 64.97 | 0.117 |
| cage12 | edge-then-softmax | 364.71 | 371.70 | 16.000 |
| cage12 | csr-then-softmax | 469.89 | 478.62 | 16.000 |
| cage12 | fused | 445.61 | 450.43 | 8.246 |
| p2p-Gnutella31 | edge-then-softmax | 77.57 | 120.00 | 1.129 |
| p2p-Gnutella31 | csr-then-softmax | 106.92 | 118.82 | 1.129 |
| p2p-Gnutella31 | fused | 113.62 | 120.71 | 0.564 |

Fusion reduced peak tensor allocation on every input. At cage12 it removed the intermediate tensor but was slower than the tuned separate edge pipeline. The fused row schedule must pad to the maximum degree, and its tradeoff includes a different launch geometry. The synthetic input improved markedly in eager mode while Graph timing was similar.

The reference computes FP64 dots rounded to FP32 before an FP64 softmax. FP16, BF16 and FP32 edge checks cover empty rows, odd feature width, peaked scores and Graph replay after input changes. The public fused entry point uses a two-pass fallback when the padded degree and feature tile exceed the fused limit, with a supported static degree bound up to 1024. The benchmark restricts K=64 fixtures to fused-eligible masks. Follow-up commits added checks and this fallback without changing the timed fusion.

[Nsight Systems](profile/) recorded 32 calls per path on phase 7. On synthetic, the edge and softmax kernels took 6.30 and 4.26 µs median, versus 10.11 µs for the fused kernel. On cage12, the edge and softmax medians were 151.31 and 224.86 µs, versus 458.19 µs fused. This confirms launch-count reduction and explains why wall time and Graph results differ. The trace does not measure DRAM bytes.

```sh
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --phase 1 --out results/local/sddmm-row-softmax/synthetic-1
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --matrix cage12.tar.gz --phase 1 --out results/local/sddmm-row-softmax/cage12.tar.gz-1
```

[Degree-bucketed fused row softmax](degree-buckets/)

[Single-launch degree dispatch](single-launch/)

[Fused CSR attention value aggregation](value-fusion/)

[Attention with fused empty-row writes](attention-empty-fill/)

[Attention warp and value tile sweep](attention-tiles/)

[Attention settings on additional SNAP graphs](attention-heldout/)

[Attention degree splitting with separate warp settings](attention-degree-split/)

[Multiple short attention rows per CTA](attention-row-pack/)

[Maximum degree sweep for row packing](attention-pack-limit/)

[QK feature chunks for large-degree CSR attention](attention-qk-chunks/)

[Narrow final QK tile for packed short rows](attention-pack-qk-tail/)

[Online softmax for high-degree attention rows](attention-online/)

[Parallel edge tiles and softmax merge](attention-parallel/)

[Selective parallel splitting by row degree](attention-selective/)

[Exact edge slots for parallel attention](attention-compact/)

[Native BF16 V in CSR attention and SpMM](attention-bf16-values/)

[Direct BF16 output storage in CSR attention](attention-bf16-output/)

[Tensor Core attention for compact dense windows](attention-tensor-windows/)

[Direct pitched Q/K input for CSR attention](attention-pitched-qk/)

[Online scheduling at the long-row CSR attention tile boundary](attention-long-schedule/) · [한국어](attention-long-schedule/README.ko.md)

[Direct packed QKV projection into CSR attention](attention-packed-qkv/) · [한국어](attention-packed-qkv/README.ko.md)
