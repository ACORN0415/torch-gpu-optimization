# Fused dense INT8 linear on RTX 3080

A Triton INT8 × INT8 linear accumulates into INT32 and applies FP32 per-row activation scales, per-channel weight scales and bias before writing BF16. This microbenchmark adapts the epilogue from the [Ideogram INT8 GEMM paper](https://arxiv.org/abs/2606.14598v1) to synthetic inputs and SM86.

Three fresh processes supplied five samples per shape and tile. Below are pooled medians in µs. The displayed tile is selected by the lowest pooled Graph median from five candidates. Eager columns use the same tile.

| M × N × K | Tile | Graph PyTorch INT8 | Graph Triton | Graph PyTorch BF16 | Eager PyTorch INT8 | Eager Triton |
|---|---|---:|---:|---:|---:|---:|
| 1 × 4608 × 4608 | 16 × 64 × 64 | 46.42 | 39.85 | 71.34 | 296.89 | 97.89 |
| 16 × 4608 × 4608 | 16 × 64 × 64 | 48.73 | 40.79 | 102.40 | 262.70 | 89.57 |
| 128 × 4608 × 4608 | 64 × 64 × 64 | 80.13 | 60.25 | 180.65 | 187.92 | 108.07 |
| 512 × 13824 × 4608 | 64 × 128 × 64 | 795.99 | 417.88 | 1453.31 | 858.75 | 464.92 |

PyTorch INT8 uses the same activation, weight, scales and bias. Its timed operation includes padding to M=32 in the first two cases, cropping and the unfused epilogue. The BF16 control uses tensors dequantized in advance, with bias rounded to BF16. Activation quantization and checkpoint quality are outside this microbenchmark.

At the largest shape, per-call incremental PyTorch allocator peak drops from 55.0 MiB to 13.5 MiB including the output. Prepared input tensors and any workspace outside that allocator are excluded. Nsight Systems captured 32 calls and six kernels per PyTorch INT8 call versus one Triton kernel. The PyTorch INT8 matrix multiply and the fused Triton kernel alone had medians of 361.23 and 365.26 µs respectively.

For the largest shape with the same tile, 10 interleaved Graph samples per variant gave 415.10 µs for the production row-tile-fastest implementation at `0ab7d48` and 1028.31 µs for the column-tile-fastest flattened implementation at `e63d2da`. This comparison changes launch order and program-ID arithmetic together. The wide-grid fallback retains the row-tile-fastest order.

All tested tiles matched the PyTorch INT32 accumulation and BF16 epilogue bitwise. Checks include odd M/N/K, replay after activation and scale changes, the widest allowed worst-case signed reduction, rejection one step above that limit and a launch beyond the CUDA grid.y limit. SM86 PTX contains signed INT8 Tensor Core MMA.

Run a fresh phase with `.venv/bin/python -m torch_gpu_optimization.linear.benchmarks.linear_int8_bench --phase 1 --out results/local/linear-int8/run-1`. Use phases 2 and 3 for independent samples. The GPU driver was 610.88.

[Follow-up measurement with runtime activation quantization and output error](dynamic-activation/)

[Follow-up measurement of SmoothQuant fusion and outlier shift](smoothquant/)

[Group-scaled INT8 comparison for shifted and dispersed outliers](group-scaling/)

[Replay on real Granite attention projections and held-out WikiText inputs](granite-projections/)

[Granite whole-model prefill and quality with all query and output projections quantized](granite-model/)
