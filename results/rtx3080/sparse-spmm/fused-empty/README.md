# Single-launch empty-row initialization and CSR SpMM on RTX 3080

The fused grid runs the existing active-row calculation for a prefix of program IDs and zeros groups of empty rows with the remaining IDs. The tasks write disjoint output elements and share the same row lists as the separate selective-fill path. If either task has no work, the launcher uses the remaining standalone kernel. Both paths are optional.

Three processes contributed 42 samples per cell. Pooled medians are in µs. Graph latency uses CUDA events, and eager latency uses synchronized wall time. Both reuse plans. Input archives are documented in the [public matrix study](../row-locality/public-matrices/).

| Matrix | Width | Graph natural | Graph separate | Graph fused | Eager natural | Eager separate | Eager fused |
|---|---:|---:|---:|---:|---:|---:|---:|
| cage12 | 64 | 312.36 | 332.37 | 332.12 | 319.18 | 341.23 | 340.80 |
| cage12 | 128 | 671.36 | 719.62 | 717.14 | 707.78 | 740.48 | 744.32 |
| p2p-Gnutella31 | 64 | 75.78 | 67.50 | 63.32 | 84.07 | 101.88 | 73.05 |
| p2p-Gnutella31 | 128 | 150.74 | 137.00 | 134.02 | 159.55 | 146.47 | 141.76 |

Gnutella Graph latency fell 2–6% versus separate selective fill, and eager latency fell 3–28%. The row lists require approximately 244 KiB, unchanged from selective fill. Cage12 has no empty rows, so both modes dispatch the same active-row kernel and the timing differences between them are measurement variation. This comparison covers two public matrices and leaves the natural schedule as default.

[Nsight Systems summaries](profile/) cover 32 Gnutella width-128 calls per path. The fused path launched one kernel per call with a median of 132.95 µs. The separate path launched two kernels with medians of 101.35 µs for SpMM and 35.66 µs for selective fill. The separate fill uses four warps. The fused fill inherits the active kernel's two warps. The timings capture that resource change together with the launch-count change.

All timed candidates passed against PyTorch CSR at absolute and relative tolerances of 2e-5. The fused path matched natural order exactly. Separate checks passed with width 137, multiple fill blocks, fully active and fully empty inputs, and after replaying a CUDA Graph with a poisoned output and changed dense input.

```sh
for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
  for phase in 1 2 3; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench --matrix "$matrix" --compact --phase "$phase" \
      --out "results/local/spmm-fused/$matrix-$phase"
  done
done
```
