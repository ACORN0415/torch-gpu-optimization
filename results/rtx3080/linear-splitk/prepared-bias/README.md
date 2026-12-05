# Fused bias in prepared linear on RTX 3080

`prepare_linear(a, weight, bias=bias, out=out)` adds a contiguous N-element CUDA bias in FP32 after the dot and then casts to the output dtype. The benchmark compares PyTorch linear, PyTorch addmm with a preallocated output, a prepared Triton dot followed by in-place bias addition, and the fused prepared path. Both Triton paths use the same input, 32-column tile and K=64 tile. Separate bias rounds the dot to the low-precision output dtype before adding bias. PyTorch reduced-precision reduction is disabled.

Three independent processes per shape contributed 24 samples per cell. Medians are in µs and preparation is excluded. Graph uses GPU events and eager includes synchronized wall time. Representative shape M=16, N=2048, K=4096 follows. The raw CSVs include all six shapes.

| Dtype | Clock | PyTorch linear | PyTorch addmm out | Triton separate | Triton fused |
|---|---|---:|---:|---:|---:|
| bfloat16 | eager-wall | 45.49 | 44.85 | 47.85 | 36.69 |
| bfloat16 | graph-gpu | 40.83 | 40.66 | 33.10 | 30.68 |
| float16 | eager-wall | 50.82 | 49.74 | 50.51 | 38.30 |
| float16 | graph-gpu | 45.74 | 45.74 | 33.19 | 31.19 |

At this shape the fused path improved eager latency by 18–23% versus PyTorch with output reuse. The M=1, N=512 case favored PyTorch. The other results are in the CSVs.

[Nsight Systems](profile/) captured 32 FP16 calls per method at the representative shape. PyTorch addmm and Triton fused each launched one kernel per call, with medians of 44.48 µs and 29.15 µs. Separate Triton launched two kernels with medians of 28.68 µs for the dot and 3.27 µs for bias addition.

All outputs passed comparison to an FP64 dot-plus-bias reference rounded to the requested dtype. Worst per-case RMS errors for fused and separate were 0.000100 and 0.000534 in FP16, and 0.000300 and 0.003577 in BF16. A cancellation check confirms that fused bias preserves a small residual that disappears after rounding the dot first. Separate checks cover zero-K bias broadcast, bias/output alias rejection and graph replay after changes to both input and bias. Timing metadata records the measured implementation. The follow-up adds the cancellation check without changing the kernel.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_prepared_bias_bench --phase "$phase" \
    --out "results/local/linear-prepared-bias/run-$phase"
done
```
