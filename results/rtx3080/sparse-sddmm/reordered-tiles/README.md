# Bipartite RCM for tiled SDDMM on RTX 3080

Matrix reordering can expose dense tiles for Tensor Core SDDMM. This experiment applies reverse Cuthill–McKee to the bipartite incidence graph and splits the ordering into row and column permutations. It gathers dense features through those indices and preserves original CSR output order. It uses the existing 16 × 16 Tensor Core/SIMT split with a threshold of 128 entries. This is a simple reordering experiment inspired by [block-structured SDDMM reordering](https://link.springer.com/article/10.1007/s11227-026-08606-2); it uses a different ordering algorithm.

All paths consume identical BF16 feature matrices of width 128 and output FP32. The shuffled synthetic input deliberately hides 256 disconnected complete 16 × 16 blocks with independent row and column permutations. The real masks are [cage12](https://sparse.tamu.edu/vanHeukelum/cage12) and [p2p-Gnutella31](https://sparse.tamu.edu/SNAP/p2p-Gnutella31). Matrix weights do not enter this sampled-dot workload.

Three independent processes contributed 18 samples per method and clock. Medians are in µs. Graph latency uses CUDA events and eager includes synchronized wall time. Plans are reused. The plan CSVs record CPU preparation and transfer separately, including RCM where applicable.

| Matrix | Graph SIMT | Graph natural | Graph RCM | Eager SIMT | Eager natural | Eager RCM | Dense tiles natural / RCM |
|---|---:|---:|---:|---:|---:|---:|---:|
| Shuffled blocks | 16.30 | 16.26 | 11.22 | 60.10 | 61.99 | 52.76 | 0 / 256 |
| cage12 | 407.85 | 407.59 | 407.80 | 417.20 | 417.03 | 417.54 | 0 / 0 |
| p2p-Gnutella31 | 42.45 | 42.54 | 42.41 | 62.74 | 62.34 | 61.92 | 0 / 0 |

On the synthetic input, RCM reduced Graph latency by 31% versus matched SIMT. The median preparation cost was 33 ms and the plan occupied 290 KiB, including both permutations. The direct SIMT control requires 256 KiB of supplemental row IDs. RCM preparation took about 1.98 s for cage12 and 219 ms for Gnutella. Both real matrices stayed entirely on SIMT at the chosen threshold.

[Nsight Systems](profile/) captures 32 synthetic calls on a separate seed. Median kernel durations were 12.99 µs for edge SIMT and 3.90 µs for RCM Tensor Core, each with one launch per call. Timed outputs matched an edgewise FP64 reference at absolute and relative tolerances of 2e-5. A follow-up check covers FP16, a rectangular partial tile with a SIMT tail, odd feature width and graph replay after input changes.

```sh
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --phase 1 --out results/local/sddmm-reorder/synthetic-1
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --matrix cage12.tar.gz --phase 1 --out results/local/sddmm-reorder/cage12.tar.gz-1
```
