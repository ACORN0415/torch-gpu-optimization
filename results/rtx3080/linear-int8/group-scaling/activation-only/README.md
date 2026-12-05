# Grouped activation scales with rowwise INT8 weights

The activation-only path quantizes each row in groups of 128 input channels and quantizes weights with one scale per output channel. It applies the activation scales inside the FP32 accumulation loop and applies the output-channel weight scale once after that loop. A matched control uses identical INT8 codes and repeats the weight scales into the packed group-major table to apply them inside the loop. The two paths use the same tiles. Reassociation can change floating-point rounding. The benchmark checks agreement within BF16 tolerances and checks each independent integer-dot formulation on odd shapes.

CUDA Graph pooled medians (µs). The three processes each use all eight cyclic orders and include activation quantization. Timing uses the dispersed-outlier pattern from the [group scaling experiment](../).

| M | Rowwise INT8 | Both grouped | Both grouped, packed | Activation only, scale in loop | Activation only, scale after loop |
|---|---:|---:|---:|---:|---:|
| 1 | 47.36 | 39.81 | 42.33 | 42.75 | 37.12 |
| 16 | 47.40 | 40.57 | 43.78 | 43.44 | 38.23 |
| 128 | 65.28 | 79.74 | 104.62 | 105.60 | 65.15 |
| 512 | 450.22 | 604.16 | 495.28 | 501.85 | 515.33 |

At M=512, the kernel medians from Nsight Systems were 466–485 µs as detailed in the raw summaries. The scale-after-loop kernel was slower at this shape, consistent with the Graph comparison. The benchmark measures a scale placement and scale layout change together while holding codes, tile and activation preparation fixed.

At M=512, bias-free BF16 relative L2 error on dispersed outliers was 8.31% for rowwise INT8, 1.93% for both grouped and 2.02% for activation-only grouping. On shifted outliers the three respective errors were 8.41%, 1.62% and 1.72%. These are synthetic single-layer results.

Fully grouped weight scales occupy 1.90 MiB. Rowwise weight scales occupy 0.053 MiB. Both INT8 weight tensors occupy 60.75 MiB before scales. The grouped-activation variants have the same 15.82 MiB per-call eager incremental peak tracked by the PyTorch allocator, separate from resident weights.

Run a phase with `.venv/bin/python -m torch_gpu_optimization.linear.benchmarks.linear_int8_block_bench --phase 1 --out results/local/activation-group/run-1`.
