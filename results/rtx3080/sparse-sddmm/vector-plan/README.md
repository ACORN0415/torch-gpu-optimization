# Vectorized static SDDMM tile planning

Tile classification now uses integer array keys, NumPy grouping and scatter assignment to create the same dense mappings and SIMT tails. Dense tiles retain first-seen order and the SIMT tails keep the same tile and within-tile edge order as before. For a plan with no qualifying tiles, the direct CSR-order fallback is unchanged. CUDA kernels and the density threshold are unchanged.

The benchmark interleaves the previous checkout (`57576f7`) and vectorized checkout (`3f5e678`) by phase, running previous first in each phase. Inputs, 128-wide BF16 features and planner threshold 128 match the [RCM study](../reordered-tiles/). Median preparation includes CSR classification and GPU transfer, plus bipartite RCM for the rows labeled RCM. Mask loading is excluded. Graph medians use 18 samples per method across three processes.

| Mask | Plan | Previous prep (ms) | Vector prep (ms) | Previous graph (µs) | Vector graph (µs) |
|---|---|---:|---:|---:|---:|
| Shuffled blocks | Natural | 42.08 | 5.04 | 16.81 | 16.04 |
| Shuffled blocks | RCM | 30.78 | 5.62 | 11.78 | 11.35 |
| cage12 | Natural | 1391.67 | 87.71 | 408.53 | 408.23 |
| cage12 | RCM | 2022.97 | 231.03 | 407.89 | 408.11 |
| p2p-Gnutella31 | Natural | 196.05 | 13.02 | 42.24 | 42.41 |
| p2p-Gnutella31 | RCM | 231.03 | 20.47 | 42.41 | 42.41 |

The public masks still produce no qualifying tiles. The improvement reduces wasted planning time for those masks and setup cost for the shuffled blocks. The benchmark does not measure peak CPU memory. The vectorized implementation uses temporary arrays for grouping.

[Plan parity](plan-parity.log) compares all plan fields for 646 cases, including synthetic and public masks, randomized rectangular masks, empty dimensions, natural and permuted coordinates, and thresholds from 1 to 256. Six malformed CSR or permutation cases were rejected. A follow-up preserves support for lazy negative-sign tensor views and is included in the profile run. All GPU comparisons validated FP32 outputs against FP64 sampled dots.

For each checkout, run the existing benchmark with the same inputs and phase numbers:

```sh
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --phase 1 --out results/local/sddmm-vector-plan/synthetic-1
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --phase 1 --matrix cage12.tar.gz --out results/local/sddmm-vector-plan/cage12-1
```

[Nsight Systems](profile/) recorded 32 synthetic RCM calls per checkout on a separate seed. Both launched one Tensor Core kernel per call, with the same 3.904 µs median duration.
