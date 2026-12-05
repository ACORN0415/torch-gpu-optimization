# Aligned weight pitch for prepared SIMT GEMV

[한국어](README.ko.md)

The packed layout aligns weight row starts to 128 bytes. The logical K and all matrix values stay the same. The GEMV kernel uses an explicit weight stride and masks by logical K. An already aligned view is returned unchanged. When packing makes a copy, update the packed tensor in place or repack if the original weights change.

RTX 3080 CUDA Graph medians in µs, FP16 / BF16. Each cell pools 36 batches from three processes with 12 calls per batch. Both SIMT paths prebind the same kernel settings and output buffers. Both PyTorch controls use a preallocated output and fixed transpose view.

| N × K | PyTorch original | PyTorch pitched | SIMT original | SIMT pitched |
| --- | ---: | ---: | ---: | ---: |
| 513 × 8,209 | 20.52 / 18.94 | 20.40 / 18.73 | 26.03 / 21.97 | 20.27 / 20.74 |
| 4,033 × 4,097 | 54.02 / 53.37 | 54.22 / 53.38 | 53.37 / 52.57 | 52.65 / 52.10 |
| 193 × 65,543 | 46.33 / 44.96 | 47.06 / 44.42 | 41.64 / 41.22 | 41.98 / 41.64 |
| 4,096 × 4,096 | 55.08 / 56.62 | 55.17 / 56.44 | 50.13 / 50.09 | 50.09 / 49.96 |

At 513 × 8,209, pitched SIMT beat its original layout in all three Graph comparisons per dtype. FP16 pooled latency fell 22.1%, but the pooled pitched SIMT result was only marginally ahead of pitched PyTorch in Graph and slower in eager. At 4,033 × 4,097 the FP16 SIMT Graph gain was 1.4%. The long-K SIMT Graph path slowed slightly. The aligned control already shares storage and dispatch. Dispatch defaults are unchanged.

The FP16 repack took about 85 µs at 513 × 8,209 and 162 µs at 4,033 × 4,097, including allocation and GPU synchronization. Replacing the original storage would add 48,222 and 508,158 bytes respectively. Keeping both copies also retains the entire original allocation. Packing and eager results are in the CSVs.

Nsight Systems captured 32 eager FP16 calls per layout, one GPU kernel per call. At 513 × 8,209 original and pitched medians were 19.06 and 16.74 µs. At 4,033 × 4,097 they were 52.04 and 50.85 µs. The profiles establish latency under the measured dispatch and do not isolate per-load bandwidth. [Profiles](profile/)

Both layouts passed the rounded FP64 comparison. The largest SIMT layout-to-layout difference was 0.0009765625, and the largest absolute reference error was 0.00390625. Replay checks cover misaligned source pointers, copied and reused storage, alias rejection and odd logical K.

```bash
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_pitched_bench --phase "$phase" \
    --out "results/local/simt-gemv-pitch/run-$phase"
done
```

[Unmasked loads on complete K blocks](full-k-blocks/)
