# Bias, GELU and residual in a complete linear block

[한국어](README.ko.md)

The standalone linear API accepts a bias vector. A single-split GEMM adds it to its FP32 accumulator. Split-K adds it once after FP32 reduction. The result is rounded to FP16 or BF16 before optional GELU. The activation is also rounded before any residual add. A zero-width reduction broadcasts the bias and applies the requested epilogues.

The benchmark runs an FP16 expansion linear with bias, tanh GELU, a biased down projection, and addition of the original input. The PyTorch control uses two `addmm` calls, an `aten.gelu.out` and an in-place residual add. The fused path uses two Triton linear calls with pitched activations and prepacked inputs and weights. Packing is excluded from timed replay. This is a complete workflow comparison and covers the combined effect of different matrix kernels, layouts and fusion. The PyTorch dispatch is independent of the selected Triton split count. The prepacked input is explicitly kept in sync before the mutated-input correctness replay.

Latency is measured with nine interleaved batches of 50 CUDA Graph replays in three seeded processes. The reference uses FP64 matrix products with bias followed by the corresponding FP16 rounding at each linear boundary and verifies the whole block after input mutation. Per-run maximum replay errors are recorded. Focused tests cover BF16, zero K, odd dimensions, padded output, GELU modes and residual combinations.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `3f05d25`. The profiles use the 65-row shape.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_bias_mlp_bench --seed "$seed" --out "seed-$seed.csv"
done
for spec in torch:1 fused:1 fused:4; do
  mode=${spec%:*}
  splits=${spec#*:}
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode-$splits" python -m torch_gpu_optimization.linear.benchmarks.linear_bias_mlp_bench --profile "$mode" --profile-splits "$splits"
done
```

## Results

CUDA Graph latency in µs, median across three independently seeded processes.

| Rows | Model width | Hidden width | Triton splits | PyTorch | Triton |
|---|---:|---:|---:|---:|---:|
| 65 | 513 | 2049 | 1 | 45.96 | 32.67 |
| 65 | 513 | 2049 | 4 | 45.94 | 25.74 |
| 129 | 1025 | 4097 | 1 | 186.45 | 95.46 |
| 129 | 1025 | 4097 | 4 | 174.41 | 88.31 |

The maximum absolute replay deviation from the reference is 0.0078125 at 65 rows and 0.015625 at 129 rows for both workflows. The single-split fused profile consists of two GEMM kernels. Four splits add one reduction per GEMM. The separate GELU and residual operations are absent from both fused traces.

[Caller-owned Split-K workspace reuse](workspace-reuse/)
