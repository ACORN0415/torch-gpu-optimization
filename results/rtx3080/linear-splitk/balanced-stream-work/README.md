# Stream-K-style fixed-grid work partitioning

The producer distributes the aggregate K-block iterations of all output tiles across a fixed CTA grid. A CTA writes a wholly owned tile directly and saves a partial result when a tile crosses a CTA boundary. A second kernel reduces each split tile once in deterministic order. The scratch buffer reserves two FP32 tile slots per CTA. This experiment follows the work partitioning principle in [Stream-K](https://arxiv.org/abs/2301.03598) with a separate reduction instead of the paper's full scheduling and reduction design.

RTX 3080, 68 or 136 requested CTAs. The grid caps the requested count by the number of K blocks across all tiles and uses the unsplit path when the partitions land on whole tiles. The table shows selected CUDA Graph medians in µs, FP16 / BF16. Each cell pools 42 batches over three processes and averages 12 calls per batch. The controls share the same 16 × 64 output tile and FP32 accumulation.

| M × N × K | PyTorch | Full Split-K 4 | Full Split-K 8 | Compact tail 4 | Stream 68 | Stream 136 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 × 2,176 × 4,096 | 44.97 / 39.98 | 33.88 / 33.54 | 33.92 / 33.24 | 33.54 / 33.45 | 36.27 / 36.26 | 33.96 / 33.79 |
| 16 × 4,353 × 4,099 | 65.88 / 129.92 | 106.02 / 105.47 | 110.46 / 111.79 | 129.20 / 125.87 | 141.74 / 141.23 | 114.90 / 115.29 |
| 16 × 4,864 × 4,096 | 89.77 / 89.17 | 65.78 / 66.68 | 72.75 / 72.45 | 72.88 / 74.79 | 76.07 / 75.78 | 68.91 / 67.41 |
| 16 × 1,536 × 16,384 | 88.36 / 88.24 | 82.43 / 85.21 | 81.49 / 80.81 | 84.99 / 88.06 | 92.58 / 92.16 | 83.32 / 83.28 |

For 76 output tiles, Stream 136 uses 1,114,112 bytes of scratch versus 1,245,184 for full 4-way splitting. The compact tail uses only 131,072 bytes. The 136-CTA path improved on PyTorch at some shapes, and the best fixed Split-K control remained more competitive on the selected K-heavy case. The existing dispatch defaults remain unchanged. Scratch bytes, eager timings and all seven shapes are in the CSVs.

Nsight Systems traced 32 eager FP16 calls on 16 × 4,864 × 4,096. Median summed durations were 66.71 µs for full 4-way, 70.76 µs for compact tail, 74.34 µs for Stream 68 and 69.15 µs for Stream 136. The latter used 136 producer CTAs and 135 candidate reduction CTAs. A reduction CTA writes only when it owns the first internal boundary of a split tile. [Kernel summaries](profile/)

The maximum absolute error of the Stream methods versus the FP64-based reference rounded to the output dtype was 0.001953125 in FP16 and 0.015625 in BF16. Focused CUDA Graph replay checks covered more requested CTAs than total work, odd dimensions, output reuse and one tile split into many fragments. The follow-up rejects configurations above the Triton reduction tile limit before launch. [Check log](check.log)

```bash
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_splitk_bench --stream-work --phase "$phase" \
    --out "results/local/linear-stream-work/run-$phase"
done
```

[Compact Stream-K workspace for deeper K](deep-k/)
