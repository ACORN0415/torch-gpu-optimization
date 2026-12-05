# QK feature chunks for fused CSR attention

The kernel visits QK features in tiles and accumulates FP32 partial dots per CSR edge. Softmax runs over the complete row after all feature chunks. The weighted V result still writes directly to FP32 output. The single-row and packed branches both use the selected feature tile. A tile option changes reduction association, so comparisons use error tolerances. The default still uses one full-width feature tile when it fits.

RTX 3080, BF16 Q/K and FP32 V, all widths 64. Each QK16 and QK32 measurement has a matched QK64 control with the same degree cutoff, warp count and V tile when QK64 fits. Graph event and synchronized eager medians pool three processes and 12 calls per batch. Wide-mask cases omit full-width fused controls that would execute a fallback. The probability and CSR SpMM comparators always return the same output shape.

Each cell is Graph / eager in µs. Within each row only the QK tile changes.

| Mask | Warps × V tile / packed degree limit | QK64 | QK32 | QK16 |
| --- | ---: | ---: | ---: | ---: |
| cage12 | 2 × 64 / 32 | 463.87 / 477.01 | 483.63 / 499.08 | 533.89 / 549.01 |
| cage12 | 2 × 64 / 64 | 621.61 / 635.06 | 595.88 / 609.40 | 670.25 / 684.09 |
| Gnutella | 2 × 64 / 32 | 87.85 / 99.89 | 88.23 / 100.89 | 95.15 / 105.22 |
| email-Eu-core | 4 × 16 / 64 | 22.66 / 95.77 | 18.82 / 95.80 | 24.19 / 96.09 |
| Wiki-Vote | 4 × 16 / 64 | | 71.51 / 129.96 | 67.07 / 151.27 |

For email, QK32 led Graph in each of three processes and beat the best degree split (20.48 µs) by 8.1%. Its eager median was similar to its matched QK64 control. Full-width attention without row packing led eager overall (83.47 µs). Gnutella still favored its previous full QK configuration with pack degree 16 (86.44 / 98.97 µs). On cage12, QK32 improved the slower degree-64 configuration, and the full QK degree-32 configuration was still fastest.

[Wiki-Vote](https://snap.stanford.edu/data/wiki-Vote.html) has 103,689 CSR edges and maximum row degree 893. Full QK64 exceeds the fused tile limit on this mask. QK16 cut the initial pooled Graph median by 17.6% against materialized probabilities plus natural CSR SpMM (81.41 µs). The phase-one Graph times were several times higher across all methods than phases two and three. Both chunked candidates beat natural SpMM in each process. QK32 had the lowest pooled eager median against 295.84 µs for the fastest materialized comparator. The fused paths also saved 415,232 bytes of incremental peak PyTorch allocation, which excludes prepared plans.

Three additional processes with compiled kernels cached confirmed the direction. QK16 measured 64.04 µs Graph and 103.73 µs eager, versus 77.74 µs for natural SpMM in Graph and 214.38 µs for active SpMM in eager. The Graph reduction was 17.6%. QK16 led Graph in each confirmation run. The eager order of QK16 and QK32 varied by process.

The maximum absolute reference error was 7.16e-7. Graph replay covered mixed and empty rows, partial packed bands, odd widths, and the existing fallback. Nsight Systems traced 32 warm Graph calls per path. Wiki-Vote ran in one kernel with QK16 or QK32, versus three kernels for the materialized path. Median sums of kernel durations were 62.59, 66.70, and 77.28 µs, respectively. QK16 used 168 registers per thread and QK32 used 255. On cage12 at degree limit 64, both feature tiles used 255 registers per thread. [Kernel summaries](profile/)

```sh
curl -fL https://snap.stanford.edu/data/wiki-Vote.txt.gz -o results/local/spmm-matrices/wiki-Vote.txt.gz
for phase in 1 2 3; do
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz email-Eu-core.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-qk-sweep --attention-split-sweep \
      --attention-pack-sweep --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/sddmm-attention-qk/$matrix-$phase"
  done
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-qk-sweep \
    --matrix results/local/spmm-matrices/wiki-Vote.txt.gz --phase "$phase" \
    --out "results/local/sddmm-attention-qk/wiki-Vote.txt.gz-$phase"
done
```

[Independent short-row tiles in online attention](short-row-tile/) · [한국어](short-row-tile/README.ko.md)
