# CSR-order SIMT tails for hybrid SDDMM on RTX 3080

`make_hybrid_plan(..., tail_order="csr")` processes remaining SIMT edges in ascending original CSR position. The default tail schedule visits edges in first-seen tile order. Both scatter results to the original CSR destination. Within each comparison, the tile threshold, Tensor Core assignment, feature inputs, output dtype, and residual edge set are fixed. Only their execution order changes.

This follows the [density sweep](../density-sweep/) on the same shapes and BF16 feature width 128. The synthetic mask has mixed-density blocks. The matched control is direct BF16 SIMT with no Tensor Core tiles. Three independent processes contributed 54 samples per method and cell. Medians are in µs. Graph uses CUDA events and eager uses synchronized wall time.

| Mask | Plan | Graph tile tail | Graph CSR tail | Eager tile tail | Eager CSR tail |
|---|---|---:|---:|---:|---:|
| synthetic | Direct SIMT | 12.20 | – | 59.84 | – |
| synthetic | natural-64 | 12.20 | 11.86 | 57.89 | 57.54 |
| synthetic | rcm-16 | 9.34 | 10.19 | 50.89 | 51.48 |
| synthetic | rcm-64 | 10.84 | 10.84 | 86.84 | 86.67 |
| cage12 | Direct SIMT | 399.70 | – | 411.13 | – |
| cage12 | natural-64 | 468.18 | 410.88 | 483.55 | 427.35 |
| cage12 | rcm-16 | 589.09 | 510.72 | 598.78 | 524.20 |
| cage12 | rcm-64 | 491.61 | 419.97 | 507.80 | 432.55 |
| p2p-Gnutella31 | Direct SIMT | 42.50 | – | 64.02 | – |
| p2p-Gnutella31 | natural-64 | 42.40 | 42.41 | 62.31 | 63.13 |
| p2p-Gnutella31 | rcm-16 | 74.24 | 70.66 | 91.29 | 92.90 |
| p2p-Gnutella31 | rcm-64 | 42.53 | 42.41 | 62.13 | 62.57 |

Plans with no dense tiles or no tail have the same work regardless of ordering. Those cases help characterize run-to-run variation. For the mixed cases, any speed difference can include changes to feature read locality, destination write locality and which edges share a CTA.

The timed runs passed BF16 against an FP64 per-edge reference at absolute and relative tolerances of 2e-5. A separate FP16 check compares the two schedules bit for bit on a rectangular reordered mask with interleaved tail indices, and tests both CUDA Graphs after changing input and poisoning output.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --tail-sweep --phase "$phase" \
    --out "results/local/sddmm-tail-order/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --tail-sweep --matrix "$matrix" --phase "$phase" \
      --out "results/local/sddmm-tail-order/$matrix-$phase"
  done
done
```

CSR tail ordering reduced cage12 Graph latency by 12–15% across the three matched hybrid configurations, and Gnutella RCM-16 by 4.8%. Direct SIMT retained the lowest Graph latency on both public masks. The option does not change the default.

[Nsight Systems](profile/) captured 32 cage12 calls per path at natural threshold 64. The tiled and CSR-tail variants launched the same Tensor Core kernel with medians of 4.58 and 4.56 µs. The SIMT tail median fell from 492.43 to 432.18 µs, versus 427.43 µs for direct SIMT. The profiles use a separate phase-7 seed and cover kernel durations and launch counts. They do not isolate input and output locality individually.
