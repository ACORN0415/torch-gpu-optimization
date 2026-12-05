# Compact Stream-K workspace on deeper K shapes

The compact Stream-K variant stores each CTA endpoint in the largest valid rectangle of the output tile. On an M=1 shape this removes the 15 masked rows from every scratch slot. The producer and deterministic reducer use the same compact stride. The two layouts share the 16 × 64 compute tile and the same work partition for a selected CTA count. Fixed Split-K controls now include 32, 64 and 128 splits.

RTX 3080 pooled CUDA Graph medians in µs over 57 batches across three processes, averaging 12 calls per batch. The FP16 and BF16 inputs use FP32 accumulation. The fixed split count in parentheses selects the lowest measured static split median per dtype.

| M × N × K | Dtype | PyTorch | Best fixed Split-K | Stream 68 padded / compact | Stream 136 padded / compact |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 × 63 × 131,075 | FP16 | 33.96 | 55.72 (128) | 105.47 / 79.01 | 154.20 / 106.92 |
| 1 × 63 × 131,075 | BF16 | 33.79 | 55.13 (128) | 105.05 / 78.59 | 152.66 / 106.24 |
| 1 × 191 × 65,539 | FP16 | 46.51 | 76.54 (64) | 94.04 / 94.55 | 80.04 / 80.30 |
| 1 × 191 × 65,539 | BF16 | 44.89 | 75.52 (64) | 94.21 / 94.12 | 79.96 / 79.95 |
| 4 × 383 × 32,771 | FP16 | 47.36 | 62.89 (128) | 92.84 / 93.87 | 81.92 / 81.92 |
| 4 × 383 × 32,771 | BF16 | 64.60 | 63.57 (128) | 92.67 / 92.25 | 81.49 / 81.58 |
| 16 × 1,536 × 16,384 | FP16 | 88.40 | 82.18 (16) | 91.90 / 91.99 | 83.03 / 83.03 |
| 16 × 1,536 × 16,384 | BF16 | 88.40 | 82.35 (8, 16) | 92.16 / 92.25 | 83.37 / 83.12 |

Compacting reduced Graph latency by about 31% for Stream 136 on the one-output-tile case. Across these four shapes, the fastest measured baseline remained faster than the compact path. The workspace is an explicit option and the default dispatch is unchanged. Raw CSVs include eager latency and all tested fixed split counts.

For Stream 136, padded scratch is 1,114,112 bytes. Compact logical scratch across the four shapes was 68,544, 69,632, 278,528 and 1,114,112 bytes. With FP16 inputs and output resident, observed incremental CUDA allocations for compact were 68,608, 69,632, 278,528 and 1,114,112 bytes. The first shape saved 93.8% of incremental allocation. The last shape fills every tile row so the layouts have the same size. [Allocation data](allocation.csv)

Nsight Systems recorded 32 eager FP16 calls on 1 × 63 × 131,075. Both Stream 136 layouts launched 136 producer and 135 candidate reducer CTAs, with median summed GPU kernel times of 165.29 µs padded and 111.98 µs compact. The profiled fixed 64-way and PyTorch controls took 73.14 and 31.10 µs. These timings establish kernel duration and launch counts. [Profiles](profile/)

The compact path passed independent rounded FP64 reference checks and CUDA Graph replay after input changes. Maximum absolute errors across the sweep were 0.001953125 for FP16 and 0.015625 for BF16. The benchmark profile CLI accepts the added split counts and checks the selected shape index before running.

```bash
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_splitk_bench --stream-deep --phase "$phase" \
    --out "results/local/linear-stream-deep/run-$phase"
done
PYTHONPATH=src python results/rtx3080/linear-splitk/balanced-stream-work/deep-k/allocation.py
```
