# Four-tile query reuse for SDDMM on RTX 3080

[한국어](README.ko.md)

The four-tile schedule groups 16×16 tiles that share the same logical query block into one 16×64 tensor-core product. Groups use exact 4-, 2- or 1-tile branches within a single CUDA kernel. Each 16-column subrange retains the original key block and CSR destination mapping. The SIMT edge fallback is unchanged. The extra metadata is kept per scheduled program. Grouping is optional.

The comparison uses the [paired-tile study](../) inputs and methodology and adds an uneven pattern with 1, 3, 6, or 8 dense tiles per query block plus random candidate edges. The same CSR plan, BF16 features, and FP64 reference are used with independent, paired, and up-to-four tile schedules. Results are medians across three processes with separate seeds, using seven interleaved sets of 50 CUDA Graph replays each. Schedule build time covers CPU work only, and timing excludes plan build and upload. Output size is identical across methods. Base schedule and additional metadata sizes are in the CSV.

Focused checks include all three group widths within one launch, FP16 and BF16, widths and matrix dimensions with tails, reversed feature permutations, the SIMT fallback and input changes during Graph replay. Source commit `4782b3b`. RTX 3080, driver 610.88, Nsight Systems 2025.5.2. PyTorch and Triton versions are recorded per run.

```sh
for size in 1024 4096 8192; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --quads --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for mode in paired quad; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --profile "$mode"
done
```

## Results

CUDA Graph times in µs.

| Size | Pattern | Feature width | Independent | Paired | Up to four | Seeds faster than pairs |
|---|---|---:|---:|---:|---:|---:|
| 1024 | band | 64 | 9.77 | 8.50 | 8.31 | 2/3 |
| 1024 | band | 128 | 9.58 | 9.54 | 9.77 | 1/3 |
| 1024 | mixed | 64 | 10.49 | 9.81 | 9.81 | 1/3 |
| 1024 | mixed | 128 | 11.59 | 11.63 | 11.33 | 1/3 |
| 1024 | singleton | 64 | 8.01 | 8.42 | 8.29 | 2/3 |
| 1024 | singleton | 128 | 8.48 | 8.09 | 8.01 | 3/3 |
| 1024 | uneven | 64 | 9.85 | 9.24 | 9.75 | 1/3 |
| 1024 | uneven | 128 | 11.39 | 11.43 | 11.26 | 3/3 |
| 4096 | band | 64 | 15.52 | 12.68 | 11.78 | 3/3 |
| 4096 | band | 128 | 20.64 | 14.62 | 13.23 | 3/3 |
| 4096 | mixed | 64 | 17.06 | 14.58 | 14.60 | 1/3 |
| 4096 | mixed | 128 | 22.02 | 20.11 | 18.25 | 3/3 |
| 4096 | singleton | 64 | 8.56 | 8.21 | 8.34 | 0/3 |
| 4096 | singleton | 128 | 8.68 | 9.58 | 9.13 | 3/3 |
| 4096 | uneven | 64 | 16.28 | 13.99 | 13.88 | 2/3 |
| 4096 | uneven | 128 | 20.95 | 17.74 | 17.86 | 1/3 |
| 8192 | band | 64 | 26.40 | 20.48 | 19.95 | 3/3 |
| 8192 | band | 128 | 34.30 | 23.65 | 22.98 | 3/3 |
| 8192 | mixed | 64 | 30.88 | 27.12 | 26.32 | 3/3 |
| 8192 | mixed | 128 | 38.09 | 32.73 | 32.22 | 3/3 |
| 8192 | singleton | 64 | 9.85 | 9.87 | 9.71 | 3/3 |
| 8192 | singleton | 128 | 9.79 | 11.12 | 11.35 | 1/3 |
| 8192 | uneven | 64 | 27.16 | 24.20 | 24.02 | 2/3 |
| 8192 | uneven | 128 | 33.36 | 29.12 | 29.61 | 0/3 |

At 4096 and feature width 128, the four-tile schedule improves over pairs on the band and mixed masks in all three seeds. The uneven 8192, width-128 mask is slower in all three. For the 4096 band capture, both paths launch one kernel per call. Nsight reports 12.96 → 11.32 µs median kernel time and 1024 → 512 programs, with register count rising from 40 to 48 per thread and dynamic shared memory from 6144 to 10240 bytes per program. The band pair list and four-tile list both consume 8 KiB. Independent dispatch remains the default, with explicit opt-in for each grouping width.
