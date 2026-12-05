# Prepared two-layer MLP on RTX 3080

`prepare_mlp(a, up_weight, down_weight, up_bias=u, down_bias=v, out=out)` binds the tensors for a two-layer Linear–GELU–Linear block. The first kernel fuses Linear, bias and GELU and writes the hidden activation. The second linear reads it and writes the final result. The hidden buffer is reused between calls. Its capacity is M × H elements.

The PyTorch out and prepared Triton separate controls both apply GELU in place with the same hidden capacity and a preallocated final output. The prepared Triton separate and fused paths use identical GEMM tiles and FP32 bias addition, and both round the first linear result to the target dtype before GELU. The PyTorch eager and static full-graph torch.compile controls allocate outputs and use the same operands. Reduced-precision reduction is disabled.

Three independent processes contributed 30 samples per cell. Columns are pooled medians in µs. Eager timing uses synchronized wall time and Graph timing uses CUDA events. Preparation and compilation are excluded. Shapes list batch M, input D, hidden H and output N.

| Dtype | M × D × H × N | Clock | PyTorch eager | PyTorch compiled | PyTorch out | Triton separate | Prepared MLP |
|---|---|---|---:|---:|---:|---:|---:|
| bfloat16 | 1 × 2048 × 4096 × 2048 | eager-wall | 74.30 | 166.09 | 69.94 | 86.93 | 66.18 |
| bfloat16 | 1 × 2048 × 4096 × 2048 | graph-gpu | 57.26 | 56.53 | 57.13 | 57.68 | 56.15 |
| bfloat16 | 3 × 127 × 65 × 79 | eager-wall | 63.66 | 174.14 | 55.93 | 82.31 | 52.53 |
| bfloat16 | 3 × 127 × 65 × 79 | graph-gpu | 12.46 | 12.16 | 12.67 | 10.92 | 11.43 |
| bfloat16 | 16 × 2048 × 4096 × 2048 | eager-wall | 83.38 | 161.74 | 82.80 | 84.56 | 66.81 |
| bfloat16 | 16 × 2048 × 4096 × 2048 | graph-gpu | 75.26 | 71.94 | 72.41 | 59.64 | 57.51 |
| bfloat16 | 16 × 4096 × 2048 × 4096 | eager-wall | 82.65 | 161.88 | 81.65 | 83.77 | 66.18 |
| bfloat16 | 16 × 4096 × 2048 × 4096 | graph-gpu | 72.53 | 71.77 | 72.19 | 58.11 | 56.75 |
| float16 | 1 × 2048 × 4096 × 2048 | eager-wall | 69.68 | 157.82 | 70.17 | 86.64 | 65.97 |
| float16 | 1 × 2048 × 4096 × 2048 | graph-gpu | 57.94 | 57.34 | 57.86 | 58.62 | 56.75 |
| float16 | 3 × 127 × 65 × 79 | eager-wall | 64.70 | 175.62 | 55.42 | 86.33 | 50.12 |
| float16 | 3 × 127 × 65 × 79 | graph-gpu | 13.52 | 12.76 | 13.57 | 13.23 | 12.63 |
| float16 | 16 × 2048 × 4096 × 2048 | eager-wall | 91.56 | 182.87 | 91.17 | 111.03 | 72.14 |
| float16 | 16 × 2048 × 4096 × 2048 | graph-gpu | 77.99 | 77.78 | 78.04 | 59.43 | 57.34 |
| float16 | 16 × 4096 × 2048 × 4096 | eager-wall | 85.74 | 176.46 | 84.63 | 91.30 | 66.25 |
| float16 | 16 × 4096 × 2048 × 4096 | graph-gpu | 74.79 | 74.50 | 74.67 | 59.14 | 57.51 |

Across the two batch-16 shapes, the prepared MLP lowers eager latency by 19–22% versus PyTorch with output reuse. Graph latency is 20–26% below the tested compiled PyTorch path. The matched Triton separate comparison shows a smaller 2–4% Graph reduction. At the odd BF16 shape, separate Triton has a lower Graph median. The explicit reuse paths each hold one hidden tensor, 64 or 128 KiB at the batch-16 shapes. Fusion avoids writing and re-reading a separate linear result but does not reduce the persistent hidden tensor capacity versus in-place GELU. The CSV's hidden-capacity field is not allocator peak memory.

All methods passed comparison against FP64 references rounded at both linear outputs and the activation. Graph validation updates input and both biases, poisons the final output and checks replay. The output aliasing the original input is rejected.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.prepared_mlp_bench --phase "$phase" --out "results/local/prepared-mlp-inplace/run-$phase"
done
```

[Nsight Systems](profile/) recorded 32 FP16 calls at M=16, D=4096, H=2048, N=4096. The prepared MLP launched two kernels per call. Prepared Triton with separate GELU, PyTorch out and compiled PyTorch each launched three. The trace aggregates each method's two GEMM launches together. The separate Triton GELU kernel took a median of 2.30 µs. Additional GPU checks covered an erf MLP without biases, a zero hidden dimension and output aliases of either weight.
