# Separate full and partial K blocks in SIMT GEMV

[한국어](README.ko.md)

The optional bulk path reads complete K blocks without a per-lane K mask and runs a masked accumulate only on the final partial block. Output row masks stay in place. The prepared controls share the same GEMV tile shape, split count, output and scratch layout. The two pitch layouts are measured separately. The PyTorch controls and eager measurements are in the attached CSVs.

RTX 3080 Graph medians in µs, FP16 / BF16. Each cell pools 36 batches from three processes with 12 calls per batch.

| N × K | Original weight, masked | Original weight, bulk | Pitched weight, masked | Pitched weight, bulk |
| --- | ---: | ---: | ---: | ---: |
| 513 × 8,209 | 25.86 / 24.87 | 24.70 / 21.93 | 20.56 / 19.32 | 19.67 / 19.84 |
| 4,033 × 4,097 | 54.40 / 53.12 | 53.80 / 53.11 | 51.97 / 51.29 | 52.99 / 52.82 |
| 193 × 65,543 | 41.64 / 41.39 | 41.73 / 41.39 | 41.68 / 41.39 | 40.83 / 40.45 |
| 4,096 × 4,096 | 49.92 / 50.09 | 49.92 / 49.92 | 50.00 / 49.84 | 50.01 / 49.96 |

With pitched weights, bulk improved the pooled FP16 median by 4.3% at 513 × 8,209 and 2.0% at 193 × 65,543. The BF16 513 × 8,209 and both 4,033 × 4,097 results went the other way. The aligned control had nearly identical timing. The bulk option is explicit and leaves the default unchanged. It changes the load predicates while using the same number of kernels and the same workspace sizes.

Nsight Systems traced 32 eager FP16 calls on pitched layouts. At 513 × 8,209 the single kernel median was 15.94 µs masked and 15.50 µs bulk. At 193 × 65,543 the median sum of the two kernels was 40.48 and 39.68 µs. These profiles measure timing and do not establish per-load bandwidth changes. [Kernel summaries](profile/)

Both methods matched the FP64-based reference within tolerance. Maximum absolute error across the sweep was 0.00390625. A fixed-input replay comparison found no difference between masked and bulk outputs across 24 dtype/shape/pitch cases, including short K, exact tiles and input mutation after capture. [Replay comparison](check.csv)

```bash
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_pitched_bench --fast-bulk --phase "$phase" \
    --out "results/local/gemv-fast-bulk/run-$phase"
done
PYTHONPATH=src python results/rtx3080/linear-splitk/simt-gemv/weight-pitch/full-k-blocks/check.py
```
