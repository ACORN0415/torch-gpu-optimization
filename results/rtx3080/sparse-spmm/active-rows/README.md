# Skipping empty CSR rows in SpMM on RTX 3080

The optional active-row plan zero-initializes the dense output and launches SpMM only for nonempty CSR rows. A static list of their original row IDs preserves the output layout. Both Triton paths use FP32, 16 entries per tile and two warps on the same input within each run. The existing natural path remains the default.

Three processes contributed 30 samples per cell. Medians are in µs. Graph uses CUDA events. Eager includes synchronized wall time. All paths reuse prebuilt metadata.

| Matrix | Width | Graph natural | Graph active | Graph PyTorch CSR | Eager natural | Eager active |
|---|---:|---:|---:|---:|---:|---:|
| cage12 | 64 | 317.10 | 387.20 | 435.28 | 319.04 | 387.44 |
| cage12 | 128 | 684.54 | 819.07 | 1117.48 | 703.39 | 825.18 |
| p2p-Gnutella31 | 64 | 75.77 | 72.15 | 109.39 | 83.93 | 85.25 |
| p2p-Gnutella31 | 128 | 151.94 | 146.73 | 214.19 | 160.37 | 154.25 |

Gnutella has 46,199 empty rows out of 62,586. The active plan occupies approximately 64 KiB and takes 0.25–0.46 ms to prepare and transfer, excluding loading the source matrix. Cage12 has no empty rows and pays for an extra fill without reducing the grid. The results quantify the full active path including initialization, indirection and the smaller grid. An occupancy crossover would need additional controlled measurements.

[Nsight Systems](profile/) captured 32 Gnutella calls per path at width 128. The natural SpMM kernel took a median of 160.70 µs. The compact SpMM kernel took 101.06 µs, and its full output fill took 44.64 µs.

All candidates matched PyTorch CSR at absolute and relative tolerances of 2e-5. The active plan matched natural order exactly. Edge checks covered fully empty matrices and uneven rows with odd output width. Graph replay after writing NaN to the captured output and modifying the dense input reproduced the natural result exactly, including zero rows. The timing and profile artifacts record their source commits. The later test commit does not change the measured implementation.

Use the input archives and sources listed in the [public matrix study](../row-locality/public-matrices/).

```sh
for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
  for phase in 1 2 3; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench --matrix "$matrix" --compact --phase "$phase" \
      --out "results/local/spmm-compact/$matrix-$phase"
  done
done
```
