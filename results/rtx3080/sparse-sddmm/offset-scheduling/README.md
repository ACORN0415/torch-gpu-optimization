# CSR offset scheduling on RTX 3080

The row path reads GPU CSR offsets directly and reuses the left feature vector across each row. The tiled path splits rows into 16-edge tiles and stores one pair of row and start IDs per tile. All paths return values in original CSR order and passed comparison against the FP64 sampled-dot reference.

Three processes contributed five samples per input and path. CUDA Graph pooled medians are in µs.

| Pattern | Features | PyTorch CSR | Triton edge IDs | Triton CSR offsets | Triton tiled |
|---|---:|---:|---:|---:|---:|
| Uniform | 64 | 23.64 | 14.58 | 14.42 | 15.36 |
| Uniform | 128 | 31.57 | 20.99 | 20.82 | 21.33 |
| Skewed | 64 | 34.81 | 16.38 | 25.86 | 19.97 |
| Skewed | 128 | 54.53 | 28.50 | 43.01 | 29.18 |

At skewed width 128, the kernel medians captured by Nsight Systems were 26.96 µs with edge IDs, 40.21 µs with row offsets and 27.65 µs with a tiled plan. Each path uses one kernel. Eager timing is available in the raw data and varied across repetitions.

The CSR offset path uses no additional indices. The tiled path requires 32 KiB for the uniform mask and 60.75 KiB for the skewed mask, compared with 256 KiB and 366 KiB for edge IDs. Measured CPU construction and upload medians for the tiled path were 2.68 and 3.16 ms respectively. These are strategy-specific buffers, separate from the common CSR indices and the per-call allocator peak. The tiled plan depends on the CSR structure and must be rebuilt when it changes.

CUDA Graph replay passed after changing the CSR offsets for the row path. Boundary tests cover empty rows, degrees 15, 16, 17 and 65, feature widths 1, 73 and 1024, and both plan formats.
