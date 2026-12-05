# SpMM row scheduling on public matrices

The [cage12 weighted graph](https://sparse.tamu.edu/vanHeukelum/cage12) has 130,228 rows and 2,032,536 entries. The [p2p-Gnutella31 SNAP graph](https://sparse.tamu.edu/SNAP/p2p-Gnutella31) has 62,586 rows and 147,892 entries, including 46,199 empty rows. The SNAP benchmark treats edges as directed with unit weights, sums repeated pairs during CSR construction and retains missing IDs as isolated rows. Cage12 uses the Matrix Market values converted to FP32. The dense RHS is seeded FP32. All methods use the same inputs within a run.

Three processes contributed 24 samples per cell. Medians are in µs. Identity loads a permutation while preserving the original row order. Anchor sorts by first column with empty rows last.

| Matrix | Width | Graph natural | Graph identity | Graph anchor | Graph PyTorch CSR | Eager natural | Eager anchor | Eager PyTorch CSR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cage12 | 64 | 317.48 | 338.81 | 329.39 | 435.97 | 319.22 | 330.96 | 443.34 |
| cage12 | 128 | 670.59 | 710.02 | 680.41 | 1116.80 | 703.64 | 706.22 | 1131.29 |
| p2p-Gnutella31 | 64 | 75.86 | 90.92 | 99.50 | 108.12 | 84.38 | 107.31 | 119.00 |
| p2p-Gnutella31 | 128 | 156.80 | 182.53 | 201.81 | 214.52 | 165.04 | 209.21 | 224.23 |

Anchor Graph latency rose 1–4% on cage12 and 29–31% on p2p-Gnutella31 versus natural. The natural Triton schedule reduced Graph latency 27–40% against PyTorch CSR on this pair of matrices. Anchor preparation, including GPU upload and excluding dataset loading, took 1.94–4.34 ms across the four cases, with one preparation measurement per process and case. The plan uses four bytes per row.

The [Nsight Systems capture](profile/) of width-128 p2p-Gnutella31 shows one kernel per call across 32 calls per schedule. Median kernel time rose from 160.42 to 206.75 µs. All outputs passed against PyTorch CSR at absolute and relative tolerances of 2e-5, and both schedules matched exactly. Timed runs use `8d2a461`. The profiles use the subsequently validated loader in `11fb833`; the SpMM launcher is identical. SHA-256 hashes of both input archives are in the environment files.

```sh
curl -fLO https://sparse.tamu.edu/MM/vanHeukelum/cage12.tar.gz
curl -fLO https://snap.stanford.edu/data/p2p-Gnutella31.txt.gz
for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
  for phase in 1 2 3; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench --matrix "$matrix" --phase "$phase" \
      --out "results/local/spmm-matrices/$matrix-$phase"
  done
done
```

The public matrix loader uses SciPy 1.15.3 in the benchmark environment.
