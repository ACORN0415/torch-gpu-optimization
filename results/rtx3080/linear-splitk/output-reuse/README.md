# Output reuse and prebound GEMM launch on RTX 3080

The ordinary PyTorch and Triton calls allocate output. The output-buffer controls give each method its own preallocated output and hold inputs fixed. PyTorch `mm` and `mm(out=...)` share the same precomputed transpose. Triton uses 32 output columns and K tiles of 64, with one launch and no partial workspace. The prebound benchmark dispatches that same kernel directly with fixed arguments on the current device, bypassing the public wrapper's validation, grid calculation and device guard. It is a benchmark control for fixed inputs.

Three processes contributed 45 samples per cell. Graph timing measures GPU events during replay with allocations and validation outside the timed region. Eager timing measures synchronized wall time, including the public API overhead where applicable. Values are pooled medians in µs for M=16, N=2048, K=4096. Raw CSVs contain the remaining tested shapes.

| Dtype | Clock | PyTorch linear | PyTorch mm | PyTorch mm out | Triton allocating | Triton out | Triton prebound |
|---|---|---:|---:|---:|---:|---:|---:|
| bfloat16 | eager-wall | 45.07 | 44.26 | 43.62 | 55.07 | 49.50 | 35.86 |
| bfloat16 | graph-gpu | 39.77 | 39.77 | 39.68 | 29.53 | 29.53 | 29.44 |
| float16 | eager-wall | 45.43 | 44.89 | 44.14 | 55.15 | 49.68 | 36.09 |
| float16 | graph-gpu | 40.28 | 40.19 | 40.19 | 29.61 | 29.43 | 29.70 |

For this shape, output reuse reduced the public Triton call's eager latency by about 10%, while the prebound path reduced it by a further 27%. Prebound Triton was 18% faster than PyTorch with a preallocated output for both dtypes. The Triton Graph medians stayed within 0.3 µs of one another. Together these controls compare full dispatch behavior and do not isolate a single Python function or individual validation check.

Inputs and outputs passed the rounded FP64 reference checks. Separate CUDA checks rejected overlapping output storage, including a separately wrapped DLPack view, and confirmed zero-K behavior and graph replay with modified input and a reused output. The public API still allocates FP32 partial workspace when more than one split is requested.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_splitk_bench --reuse-output --phase "$phase" \
    --out "results/local/linear-reuse-final/run-$phase"
done
```

[Nsight Systems](profile/) recorded 32 FP16 invocations per method. Median kernel durations were 43.43 µs for PyTorch out, 28.50 µs for Triton out and 28.52 µs for Triton prebound, with one launch per invocation. CUDA API aggregates are included. They do not account for the complete Python-side call path.
