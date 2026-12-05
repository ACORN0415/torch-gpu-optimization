# CUTLASS and Triton Split-K source comparison

[한국어](README.ko.md)

For the logical GEMM 3 × 255 × 32,771, the tested CUTLASS output-view plan uses a physical GEMM of 3 × 256 × 32,776 and a 64×64×32 tile. The contiguous-output winner uses physical K=32,800. Both plans request 32 splits. The first 31 CUTLASS partitions each process 32 depth tiles; the last processes 33. The output grid has four N tiles and one M tile, giving 128 producer CTAs. Padding, tile bounds and split offsets follow from the benchmark wrapper and CUTLASS sources. [CUTLASS partition implementation](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/kernel/gemm_splitk_parallel.h#L110-L170)

The prepared Triton plan uses the logical dimensions with a 16×32×64 tile. It rounds up to 513 depth tiles and assigns 17 at a time. This uses 31 nonempty splits and eight N tiles, giving 248 producer CTAs. The last split has 131 valid K elements. CUTLASS allocates `3*256*32*4` = 98,304 bytes of FP32 partials, while Triton allocates `3*255*31*4` = 94,860 bytes. Both emit the partials and run a separate reduction, with different tile geometry and memory indexing. [CUTLASS workspace and launches](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/device/gemm_splitk_parallel.h#L256-L379)

The benchmark wrapper copies current activations to the padded CUTLASS buffer per call. The contiguous-output variant also copies the logical output from the padded output buffer. The earlier trace for the same shape recorded 27.36/4.58 µs for the CUTLASS output-view GEMM/reduction and 2.75 µs for its copy node. The isolated prepared Triton trace recorded 26.99/2.30 µs. These are per-node medians, collected separately from throughput measurements. [Earlier traces](../profile/)

## Isolating Triton partition boundaries

With the same FP16 input, packed weight, output and FP32 backing workspace, we compared default chunking with quotient/remainder partitioning. The balanced variant uses 32 active splits in the first shape, with one 17-tile split and 31 16-tile splits. The original chunked variant uses 31 active splits. Time is the pooled median in µs of 45 batches of 50 graph replays across three seeds. Initial execution and replay after negating the input were checked against a rounded FP64 reference.

| M × N × K | Chunked | Balanced |
| --- | ---: | ---: |
| 3 × 255 × 32,771 | 30.37 | 30.66 |
| 1 × 191 × 65,539 | 42.13 | 42.64 |
| 5 × 513 × 24,579 | 41.86 | 41.98 |
| 12 × 1,025 × 12,291 | 42.25 | 41.90 |

Balanced splitting changed the first shape by 0.29 µs in this matched test. The source shows the fixed split boundaries and the extra staging operations. The observed 8–10 µs spread occurred in repeated measurements of one prepared Triton configuration with those boundaries fixed. The two schedules tested here did not reproduce that spread in their process medians. No execution defaults changed.

Nsight Systems recorded 32 isolated graph replays per schedule for the first shape. The chunked variant took 27.04 µs in the producer and 2.27 µs in reduction. The balanced variant took 26.88 and 2.53 µs. [Profiles](profile/)

```bash
for seed in 1 2 3; do
  PYTHONPATH=src OMP_NUM_THREADS=2 python \
    results/rtx3080/linear-splitk/cutlass/deep-k/odd-packed/padded-cutlass/source-comparison/compare.py \
    --seed "$seed" > "seed-$seed.csv"
done
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv)
