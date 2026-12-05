# Tail-only Split-K with wider tiles on RTX 3080

[한국어](README.ko.md)

The tail-only producer can use 32- or 64-row tiles, group complete prefix tile rows, and pipeline the full K tiles separately from the optional masked final tile. Only the suffix of a partial wave writes FP32 partials. The producer writes the rest directly to the output. Grouping preserves the row-major mapping of the suffix, so its compact workspace still reserves only the valid output elements. A wave is a logical group of 68 or 136 CTAs on the RTX 3080.

The configurations in the CSV use 64 output columns, K tile 32, three producer stages and compact workspace. The grouped variants interleave up to four complete prefix tile rows. The row-major variant uses the same work partition as grouped 64×2 and isolates the effect of prefix traversal. The shape 257×4032×3072 was added after the configuration sweep.

Each of three independent seeds contributed seven interleaved CUDA Graph batches of 50 replays. The harness uses shared FP16 inputs, FP32 accumulation and a reused output allocation for all paths. Every supported combination passed the FP64 reference and changed-input replay checks. The targeted suite also exercises FP16/BF16, padded and compact storage, odd dimensions, empty K, grouped traversal, and no-split dispatch.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, CUTLASS v3.8.0, source `568fc48`.

## Results

Pooled graph medians in µs. The tail column selects the lowest median among the four tested variants. CUTLASS selects its lowest measured median across schedules and tile sizes. Scratch is the tail configuration's FP32 workspace.

| M × N × K | Tail Split-K | Tail scratch | Triton unsplit | CUTLASS |
| --- | ---: | ---: | ---: | ---: |
| 129 × 4096 × 2048 | 91.79 | 28 KiB | 108.42 | 108.11 |
| 512 × 4096 × 4096 | 618.97 | 1.125 MiB | 634.04 | 579.71 |
| 513 × 4096 × 4096 | 666.30 | 16 KiB | 683.13 | 653.46 |
| 64 × 4384 × 4096 | 121.98 | 16 KiB | 104.18 | 123.74 |
| 65 × 2049 × 1025 | 32.30 | 1.016 MiB | 36.74 | — |
| 257 × 4032 × 3072 | 277.57 | 43 KiB | 294.20 | 270.99 |

At M=512 and M=513 the grouped two-way tail improved on Triton's unsplit path. It was 6.8% and 2.0% slower than CUTLASS Stream-K, using 87% and 99% less scratch, respectively. At M=129 the row-major two-way tail had the fastest pooled median, beating the corresponding CUTLASS regular GEMM in two of three per-process medians. Grouping helped at M=513 in all three processes and lost to row-major in two of three at M=129. The option stays opt-in.

Nsight Systems recorded 32 eager calls at M=512. The grouped tail producer and reducer medians were 294.51 and 3.17 µs. With the same partition and row-major traversal they were 311.70 and 3.68 µs. Unsplit Triton and native CUTLASS Stream-K each launched one kernel, with medians of 296.76 and 272.45 µs. These are separate captures from the graph timing above.

[512 grouped](case-1-triton-tail-64x2.csv) · [512 row-major](case-1-triton-tail-64x2-row-major.csv) · [512 unsplit](case-1-triton-unsplit.csv) · [512 CUTLASS](case-1-cutlass-streamk-128.csv) · [64 tail](case-3-triton-tail-32x2.csv) · [64 CUTLASS](case-3-cutlass-streamk-64.csv)

## Reproduce

Build the native library using the [CUTLASS comparison commands](../README.md#reproduce).

```bash
python -c 'from torch_gpu_optimization.linear.benchmarks.linear_splitk_bench import check_edges, check_tail_edges, check_stream_edges; check_edges(); check_tail_edges(); check_stream_edges()'
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench --tail-tiles --library /tmp/cutlass-linear.so \
    --seed "$seed" --out "/tmp/tail-tiles-$seed.csv"
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --sample=none -o /tmp/tail-tiles-profile python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench \
  --tail-tiles --library /tmp/cutlass-linear.so --case 1 --profile triton-tail-64x2
nsys stats --report cuda_gpu_kern_sum --format csv /tmp/tail-tiles-profile.nsys-rep
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv) · [Correctness checks](correctness.txt)
