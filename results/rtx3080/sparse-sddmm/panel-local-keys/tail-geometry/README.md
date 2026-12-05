# SIMT tail launch geometry for hybrid SDDMM

[한국어](README.ko.md)

`sampled_dot_hybrid` now accepts `tail_edges_per_program` (4, 8, 16, or 32) and `tail_num_warps` (1, 2, or 4). A single plan can be used with different launch settings. For a compressed plan, the kernel still decodes one base row per eight edges. A four-edge program shares that base with the next program. Programs with 16 or 32 edges read multiple bases and mask reads past the end of the tail. The default remains eight edges with four warps.

## RTX 3080 results

The sweep holds the mask, panel tiling, CSR tail order, feature tensors, numerical output and index encoding fixed when comparing launch geometry. It uses BF16 inputs, FP32 outputs and a minimum of 64 samples per Tensor Core tile. Each of three seeds contributes nine timing batches, with two replays of a 16-call CUDA Graph per batch. Matrix fixtures and raw results are linked below.

The table shows pooled medians in µs. Launch labels count edges and warps per block. All timed columns except standalone SIMT use the same compressed plan for that row.

| Width | Mask | E8 W4 | E32 W4 | Fastest tested hybrid launch | Standalone compact SIMT |
| ---: | --- | ---: | ---: | --- | ---: |
| 64 | bcsstk17 | 30.14 | 24.64 | 24.38 (E32 W2) | 28.38 |
| 64 | p2p-Gnutella31 | 26.11 | 17.70 | 17.70 (E32 W4) | 18.11 |
| 128 | bcsstk17 | 38.75 | 34.59 | 34.59 (E32 W4) | 49.89 |
| 128 | p2p-Gnutella31 | 39.58 | 39.36 | 38.94 (E8 W2) | 40.13 |
| 128 | ca-HepTh, holdout | 12.03 | 11.39 | 11.39 (E32 W4) | 11.33 |
| 128 | email-Eu-core, holdout | 7.68 | 7.42 | 7.30 (E16 W4) | 5.38 |
| 257 | bcsstk17 | 120.64 | 168.83 | 80.22 (E4 W1) | 560.38 |
| 257 | p2p-Gnutella31 | 175.97 | 299.39 | 95.49 (E4 W1) | 351.33 |
| 257 | wiki-Vote | 125.86 | 158.46 | 50.85 (E4 W1) | 171.94 |

At width 64, E32 W4 improved all five compressed plans over E8 W4 by 8.8% to 35.3%. At width 257, E4 W1 improved all five by 33.5% to 59.6%. The reduction kernel spans the next power of two along the feature dimension, so width 257 uses a 512-lane feature axis. With the same E32 W4 setting that performed well at width 64, the wide case uses a much larger per-block tile. The two holdout masks at width 128 had no eligible Tensor Core tiles, and standalone SIMT remained competitive.

The 816 comparisons passed against an FP64 reference rounded to FP32 and replay after the inputs changed. The maximum initial absolute error was 4.58e-5. The focused GPU tests cover 672 FP16/BF16 cases using odd feature width, partial last programs, both tail orders, and raw and compact plans. The E4 and E32 launches also passed the changed-input graph test. Independent review checked 4,128 indexing cases and executed 36 reference comparisons using the Triton CPU interpreter. [GPU log](correctness.txt)

## Nsight Systems

Each trace contains 32 single-call graph replays. For bcsstk17 at width 128, increasing from E8 W4 to E32 W4 reduced the SIMT median from 14.95 to 10.24 µs, with Tensor Core medians of 24.99 and 25.12 µs. The SIMT grid shrank from 7,547 to 1,887 blocks. For p2p-Gnutella31 at width 64, the same change reduced the SIMT node median from 29.83 to 18.26 µs. At width 257 on that mask, E4 W1, E8 W4 and E32 W4 measured 96.19, 178.31 and 307.39 µs. Those launches used 88, 56 and 206 registers per thread, respectively. These are node-level measurements, separate from the throughput table. [Raw profiles and launch resources](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `0f32f95`. The base fixtures are listed in the [panel experiment](../README.md). The two additional masks are SNAP ca-HepTh and email-Eu-core.

```bash
export OMP_NUM_THREADS=2
for seed in 1 2 3; do
  for width in 64 128 257; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
      --minimum 64 --tail-geometry --width "$width" --seed "$seed" --out "k$width-seed-$seed.csv"
  done
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-geometry --holdout --seed "$seed" --out "holdout-seed-$seed.csv"
done
PYTHONPATH=src python results/rtx3080/sparse-sddmm/panel-local-keys/tail-geometry/check.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o k257-case3-compact-e4-w1 \
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-geometry --width 257 --case 3 --profile compact-e4-w1
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace --format csv k257-case3-compact-e4-w1.nsys-rep
```

[Width 64](k64-seed-1.csv) · [Width 128](k128-seed-1.csv) · [Width 257](k257-seed-1.csv) · [Holdout](holdout-seed-1.csv)
