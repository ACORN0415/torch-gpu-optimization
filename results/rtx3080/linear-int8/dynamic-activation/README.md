# Online activation INT8 quantization on RTX 3080

The online kernel computes each BF16 row's maximum magnitude, then stores the FP32 scale and nearest-even INT8 codes. The existing Tensor Core linear consumes those codes and prequantized weights and writes BF16. The PyTorch INT8 control uses the same quantization rule and performs scaling and bias after `torch._int_mm`. Static weight preparation is outside timing. BF16 uses the original BF16 inputs, weights and bias.

Pooled medians in µs from three fresh processes, five samples per process. M=1, 16 and 128 use N=K=4608. M=512 uses N=13824 and K=4608.

| M | Graph BF16 | Graph PyTorch INT8 | Graph Triton INT8 | Eager BF16 | Eager PyTorch INT8 | Eager Triton INT8 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 73.73 | 71.59 | 47.27 | 78.63 | 367.78 | 121.03 |
| 16 | 106.24 | 81.49 | 48.13 | 110.92 | 370.13 | 120.79 |
| 128 | 185.34 | 128.85 | 68.60 | 190.39 | 323.21 | 121.28 |
| 512 | 1318.83 | 972.88 | 407.04 | 1331.14 | 1017.98 | 423.69 |

For M=512 the incremental peaks tracked by the PyTorch allocator were 13.50 MiB for BF16, 56.25 MiB for PyTorch INT8 and 15.75 MiB for Triton INT8. Static weights are excluded from these per-call peaks. Separately, the INT8 weights and FP32 weight scales occupy 60.80 MiB compared with 121.50 MiB for BF16 weights. The Nsight capture at that shape shows one CUDA kernel per BF16 call, 18 per PyTorch INT8 call and two per Triton INT8 call. Small-M PyTorch INT8 timings include padding to 32 rows.

Activation codes, scales and the final BF16 output matched the PyTorch INT8 reference exactly over all tested shapes and distributions. Relative output L2 error versus BF16 was 0.89–0.94% with Gaussian inputs and 1.35–5.36% when the first activation column was multiplied by 32. The outlier inputs were used for accuracy testing. Latency uses Gaussian inputs. These are synthetic single-layer comparisons.

`verification.log` records a rounding case that distinguishes reciprocal multiplication from division, plus checks at K=65535, 65536 and 65537. Run a new phase with `.venv/bin/python -m torch_gpu_optimization.linear.benchmarks.linear_int8_dynamic_bench --phase 1 --out results/local/linear-int8-dynamic/run-1`.
