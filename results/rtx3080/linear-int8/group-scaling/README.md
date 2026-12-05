# Group-scaled INT8 linear on RTX 3080

Each activation row and weight row has independent scales over consecutive K groups. The Triton kernel accumulates signed INT8 products in INT32 within each group, applies the scale pair in FP32 and sums across groups prior to the BF16 store. The benchmark includes dynamic activation quantization and uses prequantized weights. Short odd M and N shapes were checked against independent PyTorch INT32 GEMMs for each group size.

The table shows the largest synthetic shape, 512 × 13824 × 4608. Timing uses the dispersed-outlier distribution and reports pooled CUDA Graph medians across three processes and 15 samples per method. Errors are median relative L2 norms of output differences with respect to bias-free BF16 across three independent seeds.

| Method | Graph time (µs) | Normal error | Fixed error | Shifted error | Dispersed error |
|---|---:|---:|---:|---:|---:|
| BF16 | 1429.42 | — | — | — | — |
| Rowwise INT8 | 439.21 | 1.26% | 8.40% | 8.41% | 8.31% |
| Group 64 | 703.83 | 0.87% | 1.24% | 1.24% | 1.45% |
| Group 128 | 610.56 | 0.94% | 1.61% | 1.62% | 1.93% |
| Group 256 | 537.69 | 1.01% | 2.15% | 2.16% | 2.63% |

The outlier variants amplify four channels by 32×. Fixed amplifies channels 0–3, shifted amplifies 4–7, and dispersed amplifies 0, 256, 512 and 768. The grouped kernels use no calibration data. At M=512, group 128 took 621.29 µs eager versus 450.18 µs for rowwise INT8 and 1400.70 µs for BF16. Nsight Systems recorded two kernels per invocation for both INT8 paths.

The CSV gives eager per-call incremental peaks tracked by the PyTorch allocator. The same peak is recorded on each timing row; CUDA Graph pools and resident weights are separate. At the largest shape, group 128 requires 15.82 MiB incremental peak, compared with 15.75 MiB for rowwise INT8. Resident FP32 weight scales are 3.80, 1.90 and 0.95 MiB for group sizes 64, 128 and 256 respectively, and 0.053 MiB for rowwise INT8. Each INT8 weight tensor occupies 60.75 MiB before scales.

Run another independent phase with `.venv/bin/python -m torch_gpu_optimization.linear.benchmarks.linear_int8_block_bench --phase 1 --out results/local/linear-int8-block/run-1`. These results cover synthetic single-layer inputs on one GPU.

[Group-128 tile sweep and packed weight-scale layout](tile-sweep/)

[Activation-only group scaling and matched scale-placement control](activation-only/)
