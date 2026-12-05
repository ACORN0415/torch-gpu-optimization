# Prepared SIMT GEMV with reusable scratch

The prepared call validates once, retains fixed input and output views, and reuses FP32 partial storage when K is split. Each invocation overwrites the same output. Use in-place updates for new feature or weight values and order cross-stream uses explicitly. The compared dynamic SIMT variants use the exact same kernel settings. The PyTorch output-reuse control is `torch.mm(a, weight.T, out=output)` with its transpose view and output bound before timing.

RTX 3080 synchronized eager medians in µs, FP16 / BF16. Each cell pools 45 batches across three processes, with 12 calls averaged per batch. All methods use their ordinary forward precision with PyTorch reduced-precision reductions disabled.

| N × K | PyTorch linear | PyTorch output reuse | SIMT dynamic | SIMT output reuse | SIMT prepared |
| --- | ---: | ---: | ---: | ---: | ---: |
| 67 × 131,077 | 40.92 / 38.04 | 38.45 / 37.15 | 86.07 / 86.44 | 84.75 / 84.27 | 45.33 / 45.24 |
| 193 × 65,543 | 51.78 / 51.05 | 51.08 / 50.09 | 87.08 / 88.63 | 84.38 / 85.78 | 47.73 / 47.88 |
| 4,096 × 4,096 | 61.13 / 63.11 | 59.99 / 61.90 | 60.80 / 62.50 | 55.99 / 56.53 | 54.23 / 54.25 |
| 4,033 × 4,097 | 58.01 / 58.16 | 56.68 / 56.91 | 63.09 / 64.25 | 60.53 / 58.95 | 57.93 / 57.56 |

The prepared path beat PyTorch output reuse on N=193 and N=4,096 in every process and both dtypes. It remained slower on the other two shapes. CUDA Graph medians of prepared and dynamic SIMT differed by less than 0.3 µs because the captured launches perform the same device work. Pooled Graph and preparation values are in the raw data.

The split layouts retain 4,288 bytes of FP32 scratch at N=67 and 12,352 bytes at N=193. SIMT output reuse measured 4,608 and 12,800 bytes of incremental allocation, respectively, while prepared calls measured zero above their preallocated output and scratch. The unsplit layouts retain no scratch. The preparation timer measures binding and scratch allocation with a supplied output before kernel JIT.

Nsight Systems traced 32 FP16 eager calls on 193 × 65,543. Each path used two kernels. Median summed kernel durations were 46.35 µs for PyTorch output reuse, 40.35 µs for SIMT output reuse and 40.23 µs for prepared SIMT. Median time between the start of consecutive calls' first kernels was 50.54, 114.55 and 44.32 µs in that trace. [Kernel and launch summaries](profile/)

The GPU output passed the rounded FP64 reference check. Prepared replay checks changed activations and weights after capture and verified explicit output identity, empty output, zero K and both one- and two-kernel schedules.

```bash
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_prepared_bench --phase "$phase" --out "results/local/prepared-simt-gemv/run-$phase"
done
```
