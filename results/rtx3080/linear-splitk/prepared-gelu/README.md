# GELU epilogue in prepared linear on RTX 3080

`prepare_linear(a, weight, bias=bias, gelu="tanh", out=out)` computes the dot and adds bias in FP32, rounds to the input dtype, and evaluates GELU before storing the final output. The rounding point matches the composed linear and GELU contract. There is also an erf-based `gelu="none"` option. With K=0 and bias, the special case uses PyTorch GELU on the bias followed by a broadcast copy.

The Triton separate control uses the same prepared biased dot and then calls the GELU out operation with a preallocated activation buffer. This comparison holds preparation, reuse and GEMM tiling fixed. PyTorch controls are eager and static full-graph `torch.compile` around linear and tanh GELU. PyTorch controls allocate outputs, and reduced-precision FP16/BF16 reductions are disabled. Compilation and preparation are excluded.

Three processes contributed 24 samples per cell. Pooled medians are in µs. Eager measures synchronized wall time, and Graph measures GPU events during capture replay.

| Dtype | M × N × K | Clock | PyTorch eager | PyTorch compiled | Triton separate | Triton fused |
|---|---|---|---:|---:|---:|---:|
| bfloat16 | 1 × 512 × 4096 | eager-wall | 41.83 | 130.47 | 56.98 | 39.67 |
| bfloat16 | 1 × 512 × 4096 | graph-gpu | 18.35 | 16.77 | 21.25 | 20.14 |
| bfloat16 | 3 × 65 × 129 | eager-wall | 42.38 | 135.55 | 55.33 | 27.80 |
| bfloat16 | 3 × 65 × 129 | graph-gpu | 13.05 | 13.40 | 12.84 | 10.37 |
| bfloat16 | 16 × 2048 × 4096 | eager-wall | 66.15 | 165.10 | 65.39 | 40.17 |
| bfloat16 | 16 × 2048 × 4096 | graph-gpu | 47.79 | 47.23 | 33.28 | 31.91 |
| bfloat16 | 16 × 4096 × 4096 | eager-wall | 65.75 | 138.02 | 64.71 | 57.30 |
| bfloat16 | 16 × 4096 × 4096 | graph-gpu | 59.26 | 58.53 | 54.78 | 52.48 |
| float16 | 1 × 512 × 4096 | eager-wall | 40.88 | 134.64 | 56.78 | 31.20 |
| float16 | 1 × 512 × 4096 | graph-gpu | 13.74 | 12.93 | 19.41 | 17.79 |
| float16 | 3 × 65 × 129 | eager-wall | 41.56 | 136.76 | 55.42 | 28.04 |
| float16 | 3 × 65 × 129 | graph-gpu | 12.59 | 12.25 | 10.45 | 9.94 |
| float16 | 16 × 2048 × 4096 | eager-wall | 54.44 | 136.39 | 57.83 | 38.31 |
| float16 | 16 × 2048 × 4096 | graph-gpu | 47.87 | 47.40 | 33.11 | 31.15 |
| float16 | 16 × 4096 × 4096 | eager-wall | 65.96 | 139.18 | 67.13 | 57.65 |
| float16 | 16 × 4096 × 4096 | graph-gpu | 59.61 | 58.54 | 55.17 | 52.61 |

For M=16, N=2048, K=4096, fused Graph latency was 4–6% below the prepared separate path and 32–34% below PyTorch compiled. Fused eager latency was 30–39% below PyTorch eager. PyTorch compiled won the Graph comparison at M=1, N=512, K=4096 in both dtypes. These are shape-specific results on this device.

Timed outputs passed absolute and relative checks against an FP64 linear reference rounded to the output dtype before GELU. A separate edge check validates erf and tanh, replay after changing input and bias, zero K with bias, and operation without bias. The timed comparison uses tanh. The later test and CLI commits do not change the measured kernels.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_prepared_bias_bench --gelu --phase "$phase" \
    --out "results/local/linear-prepared-gelu/run-$phase"
done
```

[Nsight Systems](profile/) captured 32 FP16 calls at M=16, N=2048, K=4096. Median durations were 44.42 µs and 1.79 µs for the compiled PyTorch pair, 28.99 µs and 2.30 µs for prepared Triton plus separate GELU, and 28.85 µs for the single fused launch. These traces describe the tested compiler configuration and representative shape.
