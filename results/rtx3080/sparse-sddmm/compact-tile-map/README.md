# Compact tile-to-CSR destination maps on RTX 3080

[한국어](README.ko.md)

The hybrid SDDMM normally stores 256 int32 destinations per 16×16 tensor-core tile. If all 16 positions in each row are consecutive and present, the compact format stores only the 16 row bases and reconstructs each index as base plus column lane. This keeps the original CSR order, including grouped query tiles and both key-group accumulator layouts. Tile order, feature order, routing to tensor cores, and the SIMT tail are unchanged.

When all selected tiles qualify, the map uses 64 bytes per tile and needs no per-tile offset. In the mixed representation, a signed 64-bit offset per tile identifies either its row bases or its 256 explicit destinations in one data tensor. A negative entry encodes `-start-1`. The planner keeps the original representation if the mixed encoding would save no bytes. Permutations are evaluated on actual CSR destinations, so an occupied but nonconsecutive row cannot take the compact path. The optional CPU transform runs before upload. Its resident bytes exclude CPU temporaries that are used to inspect the dense map.

We compare independent tiles, four-tile query groups, and row-major key groups on the same features and plans, toggling only the output mapping. BF16 feature widths are 64 and 128. Tests include the previous band, mixed and key-rectangle patterns and a partial-tile variant that removes every fourth position on alternating key tiles. Three seeds run in separate processes at sizes 1024, 4096, and 8192. Each process interleaves seven batches of 50 CUDA Graph replays. Map size, base plan size, schedule size, CPU transform time and individual batches are recorded. Graph timing excludes preprocessing and upload.

Focused checks exercise mixed affine/explicit maps, reversed-permutation fallback, FP16/BF16, rectangular dimensions and both key orientations. The sweep checks against FP64 sampled dots cast to FP32 and asserts exact agreement with the matching dense-map path after changed-input Graph replay. Source commit `7fe9d94`. RTX 3080, driver 610.88, Nsight Systems 2025.5.2; library versions are in the CSVs.

```sh
for size in 1024 4096 8192; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --compact-maps --size "$size" --seed "$seed" \
      --patterns band partial-tiles mixed key-rectangle --out "$size-$seed.csv"
  done
done
for pattern in band partial-tiles; do
  for mode in quad compact-quad; do
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
      -o "$pattern-$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --profile "$mode" --profile-pattern "$pattern"
  done
done
```

## Results

Map sizes and Graph timing for width 128. Times are medians in µs, shown as dense → compact. Raw results include width 64.

| Size | Pattern | Map KiB | Independent | Query groups | Key groups, row-major |
|---|---|---:|---:|---:|---:|
| 1024 | band | 512 → 32 | 9.85 → 10.87 | 9.56 → 9.58 | 9.63 → 9.07 |
| 1024 | key-rectangle | 192 → 12 | 8.62 → 8.29 | 8.91 → 8.53 | 8.72 → 8.54 |
| 1024 | mixed | 320 → 20 | 11.37 → 12.55 | 11.49 → 11.61 | 11.53 → 11.22 |
| 1024 | partial-tiles | 512 → 276 | 9.56 → 11.06 | 9.73 → 9.58 | 9.67 → 9.58 |
| 4096 | band | 2048 → 128 | 20.79 → 21.85 | 13.62 → 14.09 | 13.09 → 13.21 |
| 4096 | key-rectangle | 768 → 48 | 11.12 → 12.06 | 11.08 → 11.26 | 10.22 → 10.36 |
| 4096 | mixed | 1280 → 80 | 24.51 → 22.18 | 16.42 → 17.53 | 16.83 → 16.47 |
| 4096 | partial-tiles | 2048 → 1104 | 20.91 → 22.12 | 12.76 → 16.77 | 13.27 → 13.07 |
| 8192 | band | 4096 → 256 | 34.24 → 36.39 | 22.86 → 19.11 | 22.71 → 18.92 |
| 8192 | key-rectangle | 1536 → 96 | 14.03 → 14.75 | 12.66 → 12.47 | 12.45 → 11.14 |
| 8192 | mixed | 2560 → 160 | 35.61 → 37.15 | 30.68 → 29.78 | 31.64 → 29.80 |
| 8192 | partial-tiles | 4096 → 2208 | 31.74 → 33.98 | 21.93 → 21.83 | 22.30 → 21.67 |

On the 8192 band mask with 128 features, the map falls from 4 MiB to 256 KiB. Query-group latency drops from 22.86 to 19.11 µs, while independent tiles increase from 34.24 to 36.39 µs. Partially compressible masks retain explicit destinations wherever needed. At 4096 and 128 features, the isolated Nsight capture of query groups shows band kernel medians of 11.41 → 9.44 µs and partially compressible kernel medians of 11.30 → 10.66 µs. Each capture includes 32 calls and a single tensor-core kernel per call. The interleaved CUDA Graph comparisons show mixed timing results. Compact mapping is an optional plan transform.

[Direct construction of compact maps from CSR](direct-plan/)
