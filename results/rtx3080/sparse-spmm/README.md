# Row-aware FP32 CSR SpMM on RTX 3080

[한국어](README.ko.md)

Three processes, five samples per process, pooled medians in µs. All methods use the same 4096 × 4096 CSR inputs and FP32 dense operands within each run. Graph timing uses CUDA events and eager timing includes synchronized wall time.

| Sparsity | Width | Graph PyTorch CSR | Graph row | Graph hybrid | Eager PyTorch CSR | Eager row | Eager hybrid |
|---|---:|---:|---:|---:|---:|---:|---:|
| Uniform | 64 | 20.57 | 15.45 | 16.47 | 67.62 | 64.74 | 83.92 |
| Uniform | 128 | 32.68 | 23.64 | 24.15 | 101.24 | 70.41 | 90.30 |
| Skewed | 64 | 25.00 | 23.46 | 19.46 | 79.37 | 67.16 | 87.98 |
| Skewed | 128 | 37.21 | 33.54 | 31.15 | 80.55 | 85.25 | 99.22 |

The hybrid path writes short rows directly and splits rows longer than 64 entries using FP32 atomic adds. Deterministic mode selects the row kernel. Planning assumes CPU-resident static offsets. The CSV records plan upload time separately. Nsight Systems identified four CUDA kernels per PyTorch call, one for the row path, and two for hybrid in the skewed width-64 case. GPU performance counters were unavailable on this host.

[RSH-SpMM](https://arxiv.org/abs/2603.08734) motivates splitting by row length. This experiment uses Triton FP32 SIMT kernels and synthetic matrices.

[Row tile depth and warp count sweep](row-tiles/)

[COO edge chunks and segmented scans at small output widths](skinny-coo-grid/)

[CSR row schedules for clustered and independent indices](row-locality/)

[Skipping empty rows on public matrices](active-rows/)

[Selective initialization of empty rows](selective-fill/)

[Single-launch calculation and empty-row fill](fused-empty/)

[Controlled empty-row fraction sweep](empty-sweep/)

[Matched comparison of random and contiguous empty rows](empty-layout/)

[64- versus 128-column active tiles](wide-tiles/)

[Row-window Tensor Core and SIMT hybrid](row-window-hybrid/)

[Grouped neighbors for Tensor Core SpMM](clustered-windows/)

[Row-relative byte gather maps](byte-gather-map/)

[Prepared fixed CSR weights and warp comparison](prepared-weights/)

[Independent Tensor Core and residual warp counts](branch-warps/)

[Grouped empty rows in hybrid SpMM](hybrid-empty-fill/)

[Output channel tiling](output-channels/)

[Aligned dense input row strides](input-pitch/)

[Specialized final channel tiles](final-channel-tile/)

[Aligned output rows and downstream copy cost](output-pitch/)

[Fused bias and ReLU](bias-relu/)

[Direct BF16 output stores](bf16-store/)

[BF16 activations across two SpMM layers](bf16-chain/)

[Direct BF16 stores at both SpMM layer boundaries](bf16-final/)

[FP16 sparse weight decomposition and cuSPARSELt on RTX 3080](weight-split/)

[Native TileSpMM comparison with complete SpMM CUDA Graph replay](tilespmm/)

[Packed short rows for CSR SpMM](packed-short-rows/)

[Measured plan selection for fixed CSR inference](prepared-tuning/)

[Compact unsigned CSR column IDs](compact-column-ids/)

[Automated multi-shape SpMM suite and load balancing](row-window-hybrid/k-buckets/suite/)

[Selective long CSR rows with wider K or multiple CTAs](row-window-hybrid/long-rows/)

[Contiguous empty-run filling with a combined grid](row-window-hybrid/empty-runs/)

[Fixed-buffer launch binding and lower host submission overhead](row-window-hybrid/launch-binding/)

[Native BlockSmith FP16 reproduction](blocksmith/)

[Natural CSR row groups](natural-csr/README.md) compares an opt-in GPU path that groups adjacent CSR rows with no row plan.
