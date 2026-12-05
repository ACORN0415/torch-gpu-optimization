# Wide output tiles for CSR SpMM on RTX 3080

The optional `block_n=128` active tile processes 128 output columns at a time. At output width 128, this halves the active program count and removes the second tile's CSR row and entry loads. The FP32 operands, 16 entries per reduction tile, two warps per active program and plans are held fixed. The fused empty-row tile remains 128 columns wide. At output width 64, a wider active tile still launches the same number of active programs and masks half its lanes. The default and segmented configurations retain 64-column tiles.

Three separate processes contributed 54 samples per cell. Medians are in µs. Graph uses CUDA events and eager uses synchronized wall time. See the [public matrix study](../row-locality/public-matrices/) for input sources and checksums.

| Matrix | Width | Clock | Natural 64 | Natural 128 | Fused 64 | Fused 128 |
|---|---:|---|---:|---:|---:|---:|
| cage12 | 64 | eager-wall | 324.27 | 420.40 | 344.71 | 435.61 |
| cage12 | 64 | graph-gpu | 313.60 | 410.15 | 334.72 | 425.13 |
| cage12 | 128 | eager-wall | 701.28 | 641.12 | 730.28 | 664.74 |
| cage12 | 128 | graph-gpu | 676.48 | 627.71 | 717.43 | 653.06 |
| p2p-Gnutella31 | 64 | eager-wall | 80.13 | 97.87 | 70.75 | 76.98 |
| p2p-Gnutella31 | 64 | graph-gpu | 75.52 | 98.01 | 63.14 | 71.17 |
| p2p-Gnutella31 | 128 | eager-wall | 160.02 | 151.93 | 140.91 | 141.21 |
| p2p-Gnutella31 | 128 | graph-gpu | 151.21 | 144.68 | 132.91 | 133.12 |

At output width 128, widening the natural tile reduced Graph latency by 7.2% on cage12 and 4.3% on p2p-Gnutella31. Widening Gnutella's fused path moved Graph latency by only 0.2% in the opposite direction. At width 64 every 128-column variant regressed. Cage12 has no empty rows, so its fused configurations use the active-row launch without any fill.

[Nsight Systems](profile/) at output width 128 on Gnutella recorded one fused launch per call over 32 calls per tile. Median kernel durations were 132.47 µs with the 64-column tile and 132.10 µs with the 128-column tile. The trace measures elapsed kernel time and launch count. It does not quantify how much traffic was saved.

All timed results passed at absolute and relative tolerances of 2e-5 against PyTorch CSR. An odd-width check at width 137 observed FP32 rounding differences at the 1e-7 scale across tile widths. Empty rows remained exactly zero. The caller can opt into the wider tile when supported by workload measurements.

```sh
for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
  for phase in 1 2 3; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench --matrix "$matrix" --wide-tiles --phase "$phase" \
      --out "results/local/spmm-wide/$matrix-$phase"
  done
done
```
