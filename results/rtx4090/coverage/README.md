# RTX 4090 validation of four optimization experiments

Measured with PyTorch 2.14.1+cu126, Triton 3.8.0, and NVIDIA driver 560.28.03 on a shared RTX 4090. The project benchmark source is based on `0d05c76`. Timing and allocation results describe these workloads and are not runtime defaults.

## MoE weighted output combination

This benchmark builds the upstream [vLLM v0.34.0 CUDA reducer](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/csrc/moe/moe_align_sum_kernels.cu) with the local CUDA 12.6 toolkit, and loads its unchanged [Triton FP16 down kernel](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/model_executor/layers/fused_moe/fused_moe.py) from the same source revision. The down comparison starts at the same logical expert activations, weights and routing probabilities with each implementation's layout and route metadata prepared. It times the down projection, routing-weight multiplication and tokenwise sum. It excludes the gate/up projection, preparation and the rest of vLLM. Both projection implementations use a 64×128×32 tile. vLLM rounds weighted contributions before reduction, so the low-precision rounding point differs.

| 1,024 tokens, balanced top-8 | Wall (µs) | CUDA Graph (µs) | Peak extra MiB |
|---|---:|---:|---:|
| vLLM weighted down + moe_sum | 49.74 | 38.54 | 18 |
| Project full ordered | 48.49 | 38.14 | 18 |
| Project FP32 atomics | 62.97 | 58.66 | 6 |
| Project ordered, 128-column stripes | 313.31 | 84.84 | 4 |

All paired outputs passed the numerical compare. The maximum absolute vLLM difference for the displayed shape was 0.001953. The standalone weighted comparison includes a separate FP32 materialization before the vLLM reducer. On preweighted FP16 output, which removes that materialization from the timing, the graph times for the same shape were 5.47 µs for project combine and 5.58 µs for vLLM. Use the down results to compare actual fused weighting and reduction together.

[Matched down and combine](vllm-combine/down-combine.csv) · [Standalone weighted and preweighted results](vllm-combine/combine.csv)

## Grouped GEMM schedule

A matched-tile sweep across 64–8,192 rows, 8/32/128 experts and three routing distributions ran in three processes. Rebuilding the map per call increased median paired graph time by **31.2%** over direct lookup. The prebuilt map tied the direct median under graph replay and reduced median eager latency by **17.1%**. The faster eager submissions assume a valid map already exists.

In the K=320/N=384 bundle test, which pays for one map build, mapped eager bundles improved the paired median by **8.3% at eight reuses** and **20.4% at 32**. At 32 reuses the trial selector's median was effectively tied with direct (0.05% reduction), including selection and map costs. Graph replay still slightly favored direct on the median. These results support explicit reuse when the offsets and tile are stable. [Sweep](schedule/) · [Reuse and selection](reuse/) · [Correctness](grouped-gemm-test.log)

## Linear + bias + GELU

The FP16 grid covers M=1/8/32/128 at (K,N)=(512,2048) and (1024,4096), compared with fixed-shape `torch.compile` using `max-autotune-no-cudagraphs` in three processes. At M=1 and (K,N)=(1024,4096), the fused GEMV reduced graph median time from **9.984 to 4.557 µs** and won in all three processes. At M=32 and (K,N)=(512,2048), the 32×32 tile reduced graph time from **4.864 to 4.182 µs**. The separate M=32, K=1,024, N=4,096 audit measured one kernel and **256 KiB** extra peak allocation for both compiled PyTorch and Triton, versus two kernels and **512 KiB** for eager. Compile and autotune time are excluded. [Timings](linear-gelu/) · [Kernel and allocator audit](linear-gelu/audit/audit.json)

## MoE weight quantization

The torchao 0.18.0 comparison uses pinned Granite layers 0 and 12, matched BF16 activations and fixed top-8 routes. With CUDA Graph replay at one balanced token, compiled per-expert torchao INT4 took **50.55–50.56 µs** and grouped project INT4 **123.12–123.13 µs**. At 128 balanced tokens the grouped path took **222.81–222.85 µs** versus **465.89–466.16 µs**. Project INT4 uses **27 MiB** per layer versus **36 MiB** for torchao INT4 in this packing format. Relative L2 output error against grouped BF16 was **16.60–18.54%** for project INT4 and **13.00–15.26%** for torchao INT4 across tested routes. The comparison covers the measured per-expert integration, including gather, both projections and combine. [Layer 0](torchao/layer-0/) · [Layer 12](torchao/layer-12/)

On a separate Granite window of 8,192 WikiText targets, MSE scale search changed perplexity from **17.3330 to 17.2800** for all-layer INT4 gate/up and from **16.7840 to 16.8309** for even-layer INT4 gate/up, without changing resident allocation within either pair. Activation-weighted fitting raised perplexity relative to absmax in both held-out windows. Scale fitting remains experimental. [Model timings and outputs](scales/) · [Packing and mixed-path tests](scales/correctness.log)

## Reproduce

Use the existing repository harnesses and [pinned Granite setup](../../../README.md#real-granite-moe-checkpoint-validation). Set the CUDA 12.6 toolkit path for the vLLM source build. The source checkout must include both `csrc` and `vllm/model_executor/layers/fused_moe`.

```bash
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git /tmp/vllm-v0340
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9 .venv/bin/python -m torch_gpu_optimization.moe.benchmarks.moe_vllm_combine_bench \
    --vllm-source /tmp/vllm-v0340 --out results/local/vllm-combine
```

The schedule sweep uses `python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench --repeats 3 --iterations 4`. Add `--rows 256 1024 4096 --experts 8 32 --k 320 --n 384 --reuse-counts 1 2 4 8 16 32` for reuse. The three runs use `--phase 1`, `2`, and `3`. Linear/GELU uses `python -m torch_gpu_optimization.linear.benchmarks.linear_gelu_bench --repeats 3 --static-compile --compile-mode max-autotune-no-cudagraphs --batches 1 8 32 128 --widths 512 1024` with the same phases. The audit uses `--audit --batches 1 8 32 --widths 1024`.

For torchao, use `python -m torch_gpu_optimization.moe.benchmarks.moe_torchao_bench --compile-experts --tokens 1 128 --layer 0 --phase 0` and `--layer 12 --phase 1`. Scale runs use `python -m torch_gpu_optimization.granite.benchmarks.granite_model_bench --mode int4-up --int4-group 64 --int4-scale-method absmax` or `mse` with `--eval-offset 45056 --eval-chunks 64 --long-greedy 64 --repeats 5`, with the default all-layer mask or even-index layers 0 through 22. Run `python -m torch_gpu_optimization.granite.benchmarks.granite_activation_scales` for the activation-weighted comparison. Model harnesses require `--model`, `--corpus`, and `--out`.
