# GELU fused into the pitched producer output

[한국어](README.ko.md)

The standalone linear kernel accepts GELU in the producer epilogue. With Split-K the reducer sums all FP32 partials, rounds to the output dtype, applies GELU and stores it into the requested physical stride. Single-split execution does the same rounding and activation in the matrix multiplication kernel. The intermediate has the same FP16 rounding boundary as separate linear and GELU operations.

This chain benchmark uses FP16 and tanh GELU. The separate path uses `aten.gelu.out` directly on the pitched intermediate, combining the activation and layout store in one standalone kernel. The fused path writes GELU-activated outputs in the producer or its reducer. Both use the same downstream GEMM and preallocated output. The CSV labels the separate and fused paths `copy` and `direct`, respectively. Intermediate byte counts exclude weights and split scratch. Results use three independent seeds and nine interleaved batches of 50 CUDA Graph replays. Reference checks compare intermediate and final outputs and recompute after mutating the input. The focused test adds BF16, both GELU forms, odd and empty shapes, and padded-output guards.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `f5bae68`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --gelu --seed "$seed" --out "seed-$seed.csv"
done
for splits in 1 4; do
  for mode in copy direct; do
    nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o "$mode-$splits" python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --gelu --profile "$mode" --profile-splits "$splits"
  done
done
```

## Results

CUDA Graph latencies in µs, medians across three seeded processes.

| Rows | Producer splits | Separate GELU | Fused GELU |
|---|---:|---:|---:|
| 65 | 1 | 25.17 | 23.37 |
| 65 | 4 | 27.79 | 24.97 |
| 129 | 1 | 86.55 | 80.45 |
| 129 | 4 | 85.85 | 83.05 |

At 65 rows Nsight shows one fewer CUDA kernel for each split count: three launches become two with one split, and four become three with four splits. The standalone GELU is eliminated, while the second matrix multiplication and the required Split-K reduction remain. Default calls do not apply GELU.
