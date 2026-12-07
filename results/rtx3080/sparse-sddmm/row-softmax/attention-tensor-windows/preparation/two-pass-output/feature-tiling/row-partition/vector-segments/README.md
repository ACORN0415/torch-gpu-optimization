# Vectorized preparation of CSR CTA segment plans

[한국어](README.ko.md)

The shared `make_segment_plan` expands CSR row counts into an ordered int32 array of (row, first edge) pairs with NumPy. It preserves the schedule and the short-row sentinel used by both SDDMM and SpMM. CPU parity covered 1,804 input/option combinations including empty rows, strided and negative views, segment boundaries and large integer limits. Existing GPU SDDMM and SpMM edge checks passed, including deterministic fallback.

With 16-edge segments and all rows segmented, CPU-only median planning time went from 4.83 ms to 0.17 ms on wiki-Vote, 55.62 ms to 1.14 ms on ca-AstroPh, and 95.53 ms to 1.82 ms on cage12. These are same-process comparisons with the old Python loop. The small six-row fixture was slower by 22–28 µs depending on options.

We reran the [segmented CSR attention experiment](../README.md) on RTX 3080. Preparation includes building the segment list, selecting the entries and uploading them to the GPU.

| Mask | CPU preparation and upload | Graph latency reduction | Estimated calls to recover preparation |
|---|---:|---:|---:|
| wiki-Vote | 1.16 ms | 6.84% | 82 |
| ca-AstroPh | 6.48 ms | 8.60% | 84 |

The estimate is the median per-seed projection from wall-clock preparation divided by matched Graph time savings. It does not measure request-level break-even. The segmented attention route remains experimental. Nsight on wiki-Vote measured a 135.37 µs sampled-dot median. GPU work ran under the shared lock, with no continuous Windows telemetry.

[CPU timings](cpu-timing.csv) · [GPU results](summary.csv) · [GPU checks](gpu-check.log) · [Nsight](nsys-kernels.csv)

Use [bench_cpu.py](bench_cpu.py) for the CPU comparison. Reproduce the GPU timing with the parent partition benchmark and its original flags.
