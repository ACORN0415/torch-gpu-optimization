# CSR attention tile settings on additional public graphs

The previous sweep selected one warp on Gnutella and two on cage12. Those matrices have 9.02 and 15.61 edges per active row, respectively. This follow-up tests a simple choice at a threshold of 12 edges per active row, with one warp below the threshold, two at or above it, and a 64-column V tile. The nine swept settings and the original full-width kernel serve as controls. The runtime default remains unchanged.

The benchmark reuses the raw SNAP node IDs and computes output for every row up through the largest node ID. The many empty rows include gaps in those IDs. CSR stats below come from the actual directed arrays produced by the loader. Q/K are BF16 with width 64, V and output are FP32. All configurations reuse the row plans during timing. Medians pool 36 batches across three processes, each batch averaging 12 calls.

| SNAP graph | Rows | Active | Edges | Max degree |
| --- | ---: | ---: | ---: | ---: |
| [ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html) | 26,197 | 5,242 | 28,980 | 81 |
| [ca-HepTh](https://snap.stanford.edu/data/ca-HepTh.html) | 68,746 | 9,877 | 51,971 | 65 |
| [email-Eu-core](https://snap.stanford.edu/data/email-Eu-core.html) | 1,005 | 868 | 25,571 | 334 |

The email graph uses V width 64 to keep the full-width comparator within the fused tile limit. The downloaded Wikipedia voting graph had maximum out-degree 893 and falls outside this sweep's QK tile limit. [SNAP wiki-Vote](https://snap.stanford.edu/data/wiki-Vote.html)

Times are Graph / eager in µs. The rule uses one warp for both collaboration graphs and two for email-Eu-core.

| Graph | V width | Rule (64-column tiles) | Four warps with fused empty fill | Probabilities + active SpMM | Probabilities + natural SpMM |
| --- | ---: | ---: | ---: | ---: | ---: |
| ca-GrQc | 64 | 32.90 / 80.53 | 33.71 / 79.95 | 36.74 / 137.65 | 66.99 / 139.64 |
| ca-GrQc | 128 | 47.45 / 83.82 | 73.81 / 83.15 | 51.88 / 140.54 | 114.85 / 144.33 |
| ca-HepTh | 64 | 65.02 / 85.65 | 68.27 / 84.18 | 67.37 / 142.62 | 154.24 / 154.74 |
| ca-HepTh | 128 | 100.44 / 107.16 | 154.88 / 155.65 | 108.24 / 148.85 | 278.53 / 262.62 |
| email-Eu-core | 64 | 37.21 / 81.80 | 28.24 / 79.43 | 30.59 / 138.53 | 23.68 / 136.03 |

One warp with V tile 64 gave the lowest Graph median for both collaboration graphs at both widths, saving 3.5–10.5% against active SpMM. The rule fails for email, which averaged 29.46 edges per active row and had a maximum of 334. Natural SpMM with materialized probabilities led Graph at 23.68 µs, followed by the best tile candidate, four warps with a 16-column V tile, at 24.19 µs. The full-width four-warp fusion led eager at 79.43 µs. The email Graph timings varied substantially in phase 1. The relative order of the natural pipeline and two-warp rule held in all three sessions.

All measured candidates passed quality checks against the FP64 accumulation reference with FP32 probabilities. Maximum absolute error was 7.16e-7. The archive hashes in [matrices.sha256](matrices.sha256) cover the exact benchmark inputs.

Nsight Systems traced 32 warmed calls per configuration using node-level Graph tracing. On email the median sums of kernel durations were 18.82 µs for natural SpMM plus probability generation (two kernels), 23.94 µs for full-width four-warp fusion, and 32.23 µs for the two-warp rule. The two-warp rule kernel took 32.16 µs in eager tracing, so the large eager advantage over materialization in the table should be interpreted at the host call level. ca-GrQc width 128 used one kernel at 45.33 µs median under the rule. [Kernel summaries](profile/)

```sh
mkdir -p results/local/spmm-matrices
for matrix in ca-GrQc ca-HepTh email-Eu-core; do
  curl -fL "https://snap.stanford.edu/data/$matrix.txt.gz" -o "results/local/spmm-matrices/$matrix.txt.gz"
done
for phase in 1 2 3; do
  for case in 'ca-GrQc 64' 'ca-GrQc 128' 'ca-HepTh 64' 'ca-HepTh 128' 'email-Eu-core 64'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-tile-sweep --value-width "$width" \
      --matrix "results/local/spmm-matrices/$matrix.txt.gz" --phase "$phase" \
      --out "results/local/sddmm-attention-heldout/$matrix-v$width-$phase"
  done
done
```
