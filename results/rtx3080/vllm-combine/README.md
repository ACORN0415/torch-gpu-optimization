# RTX 3080 matched vLLM MoE output combination

The RTX 4090 PR's vLLM source benchmark was reproduced with the same v0.34.0 source commit, `62d4bc3c`, on a shared RTX 3080 using PyTorch 2.14.1+cu126 and CUDA 12.6.85 (SM86). The harness directly builds the vLLM CUDA reducer and invokes its pinned Triton down kernel. Both workflows receive equivalent down inputs and prepared routes. Timings exclude route preparation. Each table entry is the median of three process-level measurements.

## Down projection and combine

At 1,024 tokens, balanced top-8, and H=1,024:

| Method | Graph µs | Eager wall µs | Peak extra allocation MiB |
|---|---:|---:|---:|
| vLLM weighted down + reducer | 111.92 | 158.17 | 18 |
| Project ordered | 110.59 | 156.91 | 18 |
| Project atomic | 130.00 | 176.45 | 6 |
| Project ordered stripes, 64 cols | 343.04 | 1,788.28 | 3 |
| Project ordered stripes, 128 cols | 177.00 | 927.33 | 4 |
| Project ordered stripes, 256 cols | 118.73 | 495.45 | 6 |
| Project ordered stripes, 512 cols | 114.74 | 261.64 | 10 |

At the same 6 MiB budget, 256-column stripes preserved ordered output and beat atomic in graph replay for both balanced and skewed top-8 (118.73 vs. 130.00 µs and 121.70 vs. 147.71 µs). Atomic was faster in eager execution. On the 256-token top-4 case, 512-column stripes reached 1.5 MiB and preserved ordered output. The smaller stripe also gives a capacity option when latency is secondary. All stripe widths matched ordered output exactly; the harness checks vLLM and atomic against the ordered path with tolerances. No runtime width rule changed.

## Standalone boundaries

At 1,024 tokens and top-8, the standalone preweighted FP16 reducers were effectively tied in CUDA Graph replay (29.75 µs for project, 29.70 µs for vLLM), both with 2 MiB extra allocation. Including a separate FP32 multiply before the vLLM reducer changes the measured scope (146.18 µs and 36 MiB versus 29.59 µs and 2 MiB for the project weighted reducer). The down-plus-combine comparison above already includes weighted projection and gives a separate, end-to-end boundary.

## Reproduce

Use the pinned [vLLM source and CUDA setup](../../rtx4090/coverage/README.md), setting `TORCH_CUDA_ARCH_LIST=8.6` for RTX 3080. The local run used NVIDIA's 12.6.3 redistributables for NVCC, CUDART and CCCL, Ninja 1.13.2, and the cuBLAS headers from the PyTorch environment. Run `python -m torch_gpu_optimization.moe.benchmarks.moe_vllm_combine_bench --vllm-source <source> --out <directory>` for the baseline. Add `--down-only --chunk-widths 64 128 256 512` for the stripe comparison.

[Baseline CSVs](baseline/) · [Stripe-width sweep](widths/)

[Nsight Systems capture and token-column tiling](nsight/README.md) separate CUDA kernel duration from launch overhead and record the exact-output layout experiment.
