# Direct SIMT edge and warp tiles for SDDMM on RTX 3080

The direct sampled-dot kernel exposes 4, 8, 16 or 32 edges per program and 1, 2 or 4 warps. Default remains eight edges and four warps. Programs compute independent FP32 dot products from BF16 inputs, keep the original CSR edge order, and write FP32 results without Tensor Core tiles or a scatter destination map. All variants use the same feature and CSR index storage within each case.

The masks are cage12, p2p-Gnutella31 and the shuffled mixed-density synthetic input from the [density study](../density-sweep/). The features have width 128. Three processes contributed 72 samples per cell. The table shows pooled medians in µs and selects the best Graph result among the tested configurations on the same samples. Eager results use that configuration. Raw CSVs include all twelve settings.

| Matrix | Default Graph | Best Graph tile | Best Graph | Default eager | Selected eager |
|---|---:|---|---:|---:|---:|
| cage12 | 406.78 | edge32-w2 | 285.65 | 415.02 | 294.39 |
| p2p-Gnutella31 | 42.41 | edge16-w4 | 41.89 | 62.51 | 61.87 |
| synthetic | 12.07 | edge16-w4 | 12.03 | 58.86 | 59.43 |

The paired results isolate changes to SIMT launch geometry, including the work per CTA and reduction layout. They do not measure cache hit rates or justify a common threshold for all masks. All timed configurations passed against an FP64 sampled-dot reference. Additional extreme-tile checks exercise FP16, BF16 and FP32, feature widths 1, 73 and 1024, and partial edge tiles.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --simt-sweep --phase "$phase" \
    --out "results/local/sddmm-simt-sweep/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --simt-sweep --matrix "$matrix" --phase "$phase" \
      --out "results/local/sddmm-simt-sweep/$matrix-$phase"
  done
done
```

cage12 improved about 30% in both eager and Graph timing, and the 32-edge, two-warp setting beat the default in all three processes. Increasing edges alone to 32 with four warps accounts for most of the observed reduction. The best Graph medians move only 1.2% for Gnutella and 0.3% for the synthetic mask, so the default is unchanged.

[Nsight Systems](profile/) captured 32 cage12 launches per setting on phase 7. The kernel median fell from 427.16 µs at 8 edges and four warps to 294.51 µs at 32 edges and four warps and 288.68 µs at 32 edges and two warps. The matching [launch metadata](profile/launch-resources.csv) shows CTA count falling from 254,067 to 63,517, with no recorded local memory per thread in these captures. An additional odd-width CUDA Graph check modified both features and sampled column IDs before replay in all three dtypes.
