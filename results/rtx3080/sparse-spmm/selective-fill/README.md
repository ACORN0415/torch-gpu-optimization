# Selective initialization for CSR SpMM on RTX 3080

The selective path zeroes empty rows in batches of 16 rows by 128 channels, then runs the same active-row SpMM kernel as the full-fill path. It skips the initialization launch when the empty list has length zero. The two static int32 lists must cover every output row exactly once. The existing natural path remains the default.

Three processes contributed 36 samples per cell. Medians are in µs. Graph uses CUDA events and eager uses synchronized wall time. Timings reuse the row plans.

| Matrix | Width | Graph natural | Graph full fill | Graph selective | Eager natural | Eager full fill | Eager selective |
|---|---:|---:|---:|---:|---:|---:|---:|
| cage12 | 64 | 316.84 | 385.28 | 338.30 | 318.50 | 387.39 | 339.58 |
| cage12 | 128 | 671.96 | 826.62 | 711.81 | 691.22 | 834.62 | 725.10 |
| p2p-Gnutella31 | 64 | 75.86 | 71.68 | 67.33 | 83.74 | 85.85 | 103.83 |
| p2p-Gnutella31 | 128 | 150.87 | 145.70 | 136.53 | 159.22 | 153.33 | 146.08 |

Gnutella selective Graph latency decreased 6% versus the full-fill path, and 10–11% versus natural order. Its width-64 eager latency increased 21% versus full fill. Cage12 has no empty rows and its selective path still lagged natural order by 6–7% in Graph replay. Neither result justifies changing the default. For Gnutella the selective plan occupies approximately 244 KiB, and plan preparation and upload took 0.49–1.44 ms across the two width cases.

[Nsight Systems summaries](profile/) show one fill and one SpMM launch per call in both Gnutella width-128 profiles, with 32 calls per path. Median fill time was 45.51 µs for full fill and 35.36 µs for selective fill. Median SpMM kernel times were 101.03 µs and 100.88 µs respectively. The captures measure duration and launches. The difference includes the selective fill's row-ID lookups and its writes, with no hardware counter measurements.

Both active paths matched the natural output exactly and passed against PyTorch CSR with absolute and relative tolerances of 2e-5. Separate checks passed at width 137, with all-empty and all-active row lists and with changed dense input plus poisoned output before graph replay. The follow-up edge-test commit does not change the timed kernels.

The [public matrix study](../row-locality/public-matrices/) identifies both input archives.

```sh
for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
  for phase in 1 2 3; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench --matrix "$matrix" --compact --phase "$phase" \
      --out "results/local/spmm-selective/$matrix-$phase"
  done
done
```
