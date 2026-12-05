# Prepared linear launch on RTX 3080

`prepare_linear(a, weight, out=out)` validates and binds fixed CUDA tensors and returns a callable that writes the same output on each invocation. Inputs can be updated in place. The binding and tensors must stay alive until work completes, and callers must use stream dependencies to order producers, launches and consumers. The default tile uses 32 output columns and K=64, with one launch and no Split-K workspace. The wrapper checks the current GPU and enters the bound device's context when needed.

Three processes contributed 48 samples per cell. Medians are in µs for M=16, N=2048, K=4096. PyTorch uses `torch.mm` with an output buffer, with reduced-precision reductions disabled. Direct launch is the fixed-device benchmark control. Graph timing measures replay, and eager timing includes synchronized wall time. Both exclude preparation.

| Dtype | Clock | PyTorch out | Triton out | Direct launch | Prepared |
|---|---|---:|---:|---:|---:|
| bfloat16 | eager-wall | 43.80 | 50.89 | 36.04 | 36.50 |
| bfloat16 | graph-gpu | 39.77 | 29.53 | 29.44 | 29.53 |
| float16 | eager-wall | 43.97 | 50.47 | 36.32 | 36.39 |
| float16 | graph-gpu | 39.94 | 29.48 | 29.61 | 29.53 |

The prepared call reduces eager latency by 17–18% versus PyTorch with output reuse on this shape. The direct launch control is within 0.5 µs. Other shapes are in the raw CSVs. This benchmark makes no dispatch-policy claim for arbitrary shapes.

FP16 and BF16 outputs passed against an FP64 reference rounded to the output dtype. Graph replay after poisoning the output and changing the input validated repeat use of the same buffer. A zero-K check validated in-place zeroing. Timing runs use the implementation commit reported in the environment JSON. Follow-up documentation and benchmark assertion changes preserve the launches measured here.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_splitk_bench --reuse-output --phase "$phase" \
    --out "results/local/linear-prepared/run-$phase"
done
```

[Nsight Systems](profile/) captured 32 FP16 calls per method. Each launched one kernel per call. Median GPU durations were 43.39 µs for PyTorch out, 28.82 µs for Triton out and 28.77 µs for the prepared path. An extra validation ran the prepared launch on a non-default stream with explicit wait dependencies and matched PyTorch. In a separate 100-iteration CPU measurement for this FP16 shape with a preallocated output, preparation took a median of 8.83 µs, excluding initial JIT compilation.
