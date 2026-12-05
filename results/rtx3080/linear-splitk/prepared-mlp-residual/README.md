# Residual epilogue in a prepared MLP on RTX 3080

`prepare_mlp(..., residual=residual, out=out)` reads a contiguous output-shaped residual in the down-projection epilogue. It adds the residual after rounding the projection output to FP16 or BF16, matching the precision boundary in a composed residual add. The bound output cannot alias residual storage. The residual can be updated in place between invocations. The block still uses one reusable hidden tensor and writes the final result directly.

The matched Triton control is the same prepared MLP followed by an in-place residual addition. PyTorch out preallocates one hidden tensor and the final output, runs GELU in place and adds the residual in place. Static full-graph torch.compile and PyTorch eager use their normal allocation behavior. Reduced-precision FP16/BF16 reductions are disabled.

Three processes contributed 36 samples per cell. Medians are in µs, excluding preparation and compilation. Graph uses CUDA events and eager uses synchronized wall time. The table focuses on batch 16. Raw CSVs include all shapes and the PyTorch eager and separate-GELU controls.

| Dtype | M × D × H × N | Clock | PyTorch compiled | PyTorch out | Triton separate residual | Triton fused residual |
|---|---|---|---:|---:|---:|---:|
| bfloat16 | 16 × 2048 × 4096 × 2048 | eager-wall | 183.38 | 88.36 | 84.96 | 69.92 |
| bfloat16 | 16 × 2048 × 4096 × 2048 | graph-gpu | 74.97 | 76.59 | 60.07 | 58.79 |
| bfloat16 | 16 × 4096 × 2048 × 4096 | eager-wall | 177.33 | 84.20 | 73.28 | 66.08 |
| bfloat16 | 16 × 4096 × 2048 × 4096 | graph-gpu | 73.59 | 74.07 | 58.79 | 57.25 |
| float16 | 16 × 2048 × 4096 × 2048 | eager-wall | 189.20 | 93.99 | 77.71 | 67.57 |
| float16 | 16 × 2048 × 4096 × 2048 | graph-gpu | 73.47 | 73.98 | 58.88 | 57.69 |
| float16 | 16 × 4096 × 2048 × 4096 | eager-wall | 183.05 | 87.25 | 75.14 | 67.38 |
| float16 | 16 × 4096 × 2048 × 4096 | graph-gpu | 73.22 | 73.34 | 58.15 | 56.53 |

At batch 16, fusion reduced Graph latency by 2–3% and eager latency by 9–18% versus the matched Triton separate residual control. Eager latency was 21–28% lower than PyTorch with output reuse. Graph latency rose slightly for the odd FP16 shape versus the matched Triton control. These results retain the same persistent hidden-buffer capacity for the explicitly prepared methods.

All timed paths passed the FP64 reference checks with rounding at the linear, activation and residual boundaries. Tests exercise changed input, biases and residual during Graph replay, exact fused-versus-separate equality on an odd-width fixture, alias rejection and the sign of zero for the zero-K residual case. The measured code commit is captured per run. The zero-K change affects only the edge path outside the timings.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.prepared_mlp_bench --residual --phase "$phase" \
    --out "results/local/prepared-mlp-residual/run-$phase"
done
```

[Nsight Systems](profile/) captured 32 FP16 calls at M=16, D=4096, H=2048, N=4096. Fused Triton launched two kernels per call, separate residual Triton launched three, and PyTorch out launched four. The separate residual kernel took a median of 1.92 µs. The GPU summaries combine the two Triton projections under the same kernel name.
