# Nsight profile of RTX 3080 MoE output combine

Nsight Systems 2025.5.2 captured 32 warmed eager operations in an NVTX range, outside routing, compilation and correctness checks. This uses synthetic FP16 down inputs with 1,024 tokens, top-8, intermediate 256 and hidden 1,024. GPU sums below divide recorded kernel durations by 32; they do not include gaps or CPU overhead.

| Scope | GPU launches per operation | Down GPU time (µs) | Combine GPU time (µs) |
|---|---:|---:|---:|
| Ordered | 2 | 76.18 | 29.45 |
| 128-column stripes | 16 | 144.995 | 23.46 |
| 256-column stripes | 8 | 97.55 | 23.05 |
| 512-column stripes | 4 | 81.93 | 28.92 |

Nsight Compute 2025.4.1 connected to the process, but the driver denied access to performance counters with `ERR_NVGPUCTRPERM`. CUDA API timestamps and CUDA kernel timings are available from Nsight Systems. No hardware-counter claim is made.

## Token-column tile experiment

The candidate loads each routing index and probability once per CTA and broadcasts them over its column tile. It preserves the FP32 accumulator order. It matched the original output bit for bit for FP16/BF16, padded row strides, odd widths, multiple top-k values, empty tokens and a changed-route CUDA Graph replay. An independent review checked the math and capture setup and identified a CUDA grid-y limit, so oversized widths fall back to the original flat launch. The benchmark comparison uses packed columns; padded row strides do not imply support for arbitrary inner strides.

Across three processes, each width and scope had 18 pairs (three token counts, two routing distributions and three processes). At hidden 1,025 the 512-column path improved graph latency by a median 2.47% (16/18 pairs), but was 7.68% slower in eager wall time. With hidden 1,024, the 512-column graph improvement was 0.41%. No new default is selected. The code exposes the layout for benchmark use.

Run `nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -o ordered .venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_combine_profile --mode ordered`, then export `cuda_gpu_kern_sum` and `cuda_api_sum` with `nsys stats`. Use `--mode chunk-512 --hidden 1025 --token-tiles` for the candidate. Run `python -m torch_gpu_optimization.moe.benchmarks.moe_combine_tiles_bench --out <directory>` for the paired benchmarks.

[Kernel summary](ordered-summary_cuda_gpu_kern_sum.csv) · [CUDA API summary](ordered-summary_cuda_api_sum.csv) · [Nsight Compute result](ncu.log) · [Run 1](tiles-1/latency.csv) · [Run 2](tiles-2/latency.csv) · [Run 3](tiles-3/latency.csv)
