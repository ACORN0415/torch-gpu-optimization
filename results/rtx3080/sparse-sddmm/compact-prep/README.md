# Lower-scratch compact SDDMM planning

The planner expands CSR rows into one owned int32 vector, obtains the maximum delta from each tile's last row, then subtracts the cloned tile bases in place before casting to the chosen unsigned dtype. It avoids allocating a per-edge int64 tile index, per-edge gathered bases and a separate int32 result for the subtraction. The int32 fallback returns the original vector before subtraction. The retained compact plan and GPU kernel are unchanged.

The benchmark uses separate checkouts of the previous and updated planner on the three [compact-row masks](../compact-rows/). Each phase uses matching seeds and 128-wide BF16 features on RTX 3080. Variant order reverses in phase 2. Preparation includes CPU construction and GPU transfer and reports the median of three processes. Graph reports the median of 24 CUDA-event samples. Times are in ms for preparation and µs for Graph.

| Matrix | Edges / warps | Previous prep | In-place prep | Previous Graph | In-place Graph |
|---|---:|---:|---:|---:|---:|
| cage12 | 8 / 4 | 36.72 | 11.38 | 422.74 | 421.68 |
| cage12 | 32 / 2 | 25.71 | 12.88 | 288.94 | 286.68 |
| p2p-Gnutella31 | 8 / 4 | 3.44 | 2.37 | 42.37 | 42.45 |
| p2p-Gnutella31 | 32 / 2 | 1.67 | 1.32 | 41.60 | 41.56 |
| Shuffled mixed blocks | 8 / 4 | 1.41 | 0.92 | 12.67 | 12.63 |
| Shuffled mixed blocks | 32 / 2 | 0.61 | 0.38 | 13.01 | 13.01 |

[Plan parity](plan-parity.log) verified 308 previous and new plans field for field, including empty offsets, partial tiles, both unsigned encodings, int32 fallback and both public masks. [GPU checks](edge-check.log) passed on all encoding boundaries after modifying features during Graph replay. Timed outputs also passed the FP64 reference checks.

The [CPU-only check](cpu-prep.csv) loaded the same cage12 offsets before timing in each fresh process, used two PyTorch CPU threads, and built one 32-edge plan. Median wall time was 38.89 → 15.23 ms. The increase in process peak RSS during that operation was 47.7 → 23.8 MiB. Peaks include allocator effects and are relative to the earlier high-water mark in each process. The final plan is 2,286,604 bytes in both variants.

[Nsight Systems](profile/) captured 32 cage12 calls per version at 32 edges and two warps. Both executed one CUDA kernel per call, with median duration 284.65 µs before and 284.67 µs after.

Reproduce the GPU-backed planner timing by running this command from both checkouts with the same matrix, Python environment and phases. The previous commit is `488e2bd` and the planner change is `52c9df6`.

```sh
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --compact-sweep --matrix cage12.tar.gz --phase 1 \
  --out results/local/sddmm-compact-prep/cage12-1
```
