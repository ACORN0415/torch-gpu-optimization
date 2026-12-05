# CSR SpMM row locality on RTX 3080

The experiment orders the CTA grid by the first column index of each CSR row. The kernel reads CSR for the scheduled row and writes the same output address as the original schedule. A stable CPU sort supplies the permutation. The approach tests a lightweight locality heuristic inspired by using shared dense-input rows to schedule sparse work. [Connectivity, Not Coordinates](https://spice.cs.umd.edu/2026_papers/Connectivity.pdf)

Each synthetic row has 16 entries. Clustered rows share a 64-column window, with windows interleaved in CSR row order. The independent control samples one column per disjoint band across the full column range. All three Triton schedules use the same FP32 inputs, 16 entries per tile and two warps. Identity uses the permutation launcher with natural row order so its contrast with the anchor schedule controls for the extra index load. Three processes contributed 24 samples per cell. All methods passed against PyTorch CSR at absolute and relative tolerances of 2e-5. The anchor order matched natural order exactly. Separate checks confirm exact equality on empty and uneven rows with output width 73.

Medians in µs. Graph uses CUDA events and eager uses synchronized wall time. Both reuse metadata.

| Size | Width | Pattern | Graph natural | Graph identity | Graph anchor | Graph PyTorch CSR | Eager natural | Eager anchor | Eager PyTorch CSR |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8192² | 64 | Clustered | 24.70 | 25.42 | 23.21 | 37.29 | 61.80 | 60.40 | 56.21 |
| 8192² | 64 | Independent | 22.78 | 23.63 | 22.66 | 34.05 | 59.02 | 58.45 | 50.17 |
| 32768² | 128 | Clustered | 312.32 | 315.78 | 142.12 | 405.97 | 321.08 | 143.92 | 416.79 |
| 32768² | 128 | Independent | 310.66 | 313.47 | 296.58 | 410.11 | 319.81 | 306.60 | 426.84 |

For the larger clustered case, Graph latency fell 54% versus natural order. The permutation uses 128 KiB there, and CPU sort plus GPU transfer took a median of 459 µs. It stays optional. [Nsight Systems](profile/) shows 32 launches per schedule for the larger clustered input. Median kernel times were 309.93 µs natural, 312.12 µs identity and 143.55 µs anchor. Reordering changes locality for dense reads, CSR reads and output writes. These traces do not measure cache hit rates or isolate their effects.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench --phase "$phase" --out "results/local/spmm-locality/run-$phase"
done
```

[Follow-up with public sparse matrices](public-matrices/)
