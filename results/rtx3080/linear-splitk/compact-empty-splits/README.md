# Omit empty deterministic Split-K partitions

[한국어](README.ko.md)

With `compact_splits=True`, the standalone linear kernel launches only the nonempty prefix of its requested partitions. For positive K, the original partition size is `ceil(ceil(K / tile_k) / splits)` K tiles, and the active prefix length is the number of those partitions required to cover K. The reducer keeps the original power-of-two width and supplies zeros for omitted lanes. Each retained program covers the same interval as in the regular kernel. The scratch tensor has shape `(active, M, N)` under this option. For zero K the epilogue fast path is unchanged, and a supplied scratch tensor uses the requested split count for validation.

Each FP16 case uses matched inputs, output buffers, tiles (32×64×32), row group 4, and requested split counts. CUDA Graph timings use nine interleaved batches of 50 replays in each of three seeded processes. Incremental allocator peaks and logical scratch bytes are recorded separately. Both paths are checked against the rounded FP64 reference and against each other exactly after mutating the input. Supplemental tests exercise BF16, caller-owned scratch, epilogues, one active split, empty K and invalid workspace rejection.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `1dd6b45`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --seed "$seed" --out "seed-$seed.csv"
done
for mode in full compact; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode" python -m torch_gpu_optimization.linear.benchmarks.linear_compact_splits_bench --profile "$mode"
done
```

## Results

Graph latency in µs, medians across three processes. Scratch bytes describe the logical temporary allocation.

| M × N × K | Requested → active | Original latency | Compact latency | Original scratch bytes | Compact scratch bytes |
|---|---:|---:|---:|---:|---:|
| 65 × 2049 × 65 | 64 → 3 | 105.45 | 12.04 | 34,095,360 | 1,598,220 |
| 129 × 1025 × 257 | 16 → 9 | 29.16 | 17.10 | 8,462,400 | 4,760,100 |
| 129 × 1025 × 2049 | 64 → 33 | 122.82 | 75.90 | 33,849,600 | 17,453,700 |
| 129 × 1025 × 2048 | 64 → 64 | 112.17 | 111.94 | 33,849,600 | 33,849,600 |

The Nsight case uses 99 output tiles. It retains two kernels per call, with the GEMM grid's split dimension dropping from 64 to 3. The option targets an existing fixed split count and is compared with that same count throughout. It remains opt-in.

[Balanced contiguous Split-K partitions](balanced/)

[Direct output for a single active partition](single-active/)

[Narrower Split-K reduction](narrow-reduce/)
