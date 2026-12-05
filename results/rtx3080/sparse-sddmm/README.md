# Fused FP32 sampled dot on RTX 3080

[한국어](README.ko.md)

The Triton kernel loads FP32 feature rows and reduces one dot product for each CSR entry, directly writing values in CSR order. The comparison uses identical 4096 × 4096 masks and feature inputs with an FP64 sampled-dot reference. Three processes contributed five samples each. The table reports pooled medians in µs.

| Pattern | Features | Graph PyTorch CSR | Graph Triton | Eager PyTorch CSR | Eager Triton |
|---|---:|---:|---:|---:|---:|
| Uniform | 64 | 20.91 | 12.63 | 174.73 | 76.88 |
| Uniform | 128 | 31.66 | 21.33 | 112.96 | 79.76 |
| Skewed | 64 | 34.90 | 16.64 | 174.71 | 95.44 |
| Skewed | 128 | 53.67 | 28.42 | 226.10 | 115.06 |

Eager incremental peak allocations tracked by PyTorch were 0.25–0.36 MiB for Triton, 0.81–1.14 MiB for PyTorch CSR and 48–138 MiB for explicit gather and multiply. Triton also requires 0.25–0.36 MiB of prebuilt row IDs. Including those row IDs brings its incremental footprint to 0.50–0.71 MiB. The CSR mask and feature inputs are shared. The reported allocator peaks exclude allocations made outside the PyTorch allocator. Preparation starts from CPU CSR offsets and is timed separately.

The skewed width-128 Nsight capture contains 32 calls per path. PyTorch uses the cuSPARSE SDDMM kernel, two copies and a fill per call. Triton uses one sampled-dot kernel. Graph replay passed with changed features and edge IDs. Edge checks cover feature widths 1, 73 and 1024, and zero edges. The launcher selects the tensor's CUDA device. This machine has one GPU, so cross-device behavior remains unmeasured.

[Follow-up comparison of direct CSR offsets and compact tile plans](offset-scheduling/)

[Tensor Core tiles and SIMT tails with matched BF16 inputs](tensor-core-hybrid/)

[Bipartite reordering before Tensor Core tile selection](reordered-tiles/)

[Vectorized static tile planning](vector-plan/)

[Tensor Core density threshold sweep](density-sweep/)

[CSR-order SIMT tail scheduling](tail-order/)

[Direct SIMT edge tile and warp sweep](simt-tiles/)

[BF16 CSR offset and segment scheduling](csr-bf16/)

[Compact row IDs for direct SIMT scheduling](compact-rows/)

[Lower-scratch preparation of compact row IDs](compact-prep/)

[Narrow column IDs with compact SIMT row metadata](compact-columns/)

[17-bit column packing for larger sparse matrices](column-bitplane/)

[Fused sampled dot and CSR row softmax](row-softmax/)

[Query reuse across paired SDDMM tiles](paired-tiles/)

[Compact CSR destination maps for tensor-core tiles](compact-tile-map/)

[Panel-local key ordering for SDDMM](panel-local-keys/)

[Fixed output buffers and prebound SDDMM launches](fixed-launch/)

[One-grid Tensor Core and SIMT dispatch](tile-tail-grid/)

[Matched BSMR, RCM and natural row orders](row-order/)

[Compact SIMT scatter destinations](tail-destinations/)

[Column bitmap scatter maps for Tensor Core tiles](compact-tile-map/column-bitmap/README.md)

[Prepared and dynamic rowwise INT8 SDDMM](rowwise-int8/README.md)

[Direct GEMM and SpMM writes to aligned SDDMM features](producer-pitch/README.md)
