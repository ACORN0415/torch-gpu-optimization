# Query reuse in hybrid SDDMM SIMT tails

[한국어](README.ko.md)

A plan built with `tail_row_segment_size=8`, `16` or `32` divides the SIMT edge stream into consecutive same-row segments. The kernel reads the query vector once for each segment, reuses it while processing successive blocks of keys, and writes the original CSR destinations. Segment descriptors contain the query row and first edge, with a terminal offset marking the end. The plan can compress column IDs independently. It does not store per-edge row IDs in this mode. Segment size is a cap, and the SIMT edge tile and warp count can be tuned separately.

## RTX 3080 results

Each comparison uses the same BF16 feature values, FP32 output, Tensor Core tiles and CSR tail order. The Tensor Core threshold is 64 edges per 16×16 tile. Latencies are pooled medians in µs from three seeds and nine batches per seed, with two replays of a 16-call CUDA Graph per batch. The two timing columns use the fastest measured flat compact and row-segment launches. Labels such as S16 E4 W1 mean a row segment cap of 16 edges, processing four edges per iteration with one warp. The synthetic row-runs fixture has 1,024 rows, 8,192 possible columns and a repeating degree sequence of 4, 15, 33, 64 and 128 uniformly sampled columns per row.

| Width | Mask | Flat compact | Row segments |
| ---: | --- | ---: | ---: |
| 128 | bcsstk17 | 32.96 | 39.23 (S32 E16 W2) |
| 128 | wiki-Vote | 16.29 | 19.49 (S32 E8 W2) |
| 257 | wiki-Vote | 51.52 | 43.49 (S16 E4 W1) |
| 257 | row-runs | 23.71 | 17.95 (S16 E4 W1) |
| 257 | ca-HepTh | 25.12 | 28.32 (S8 E4 W1) |
| 257 | email-Eu-core | 14.69 | 13.34 (S8 E4 W1) |
| 513 | bcsstk17 | 142.14 | 135.04 (S16 E4 W1) |
| 513 | wiki-Vote | 81.98 | 73.54 (S32 E4 W1) |

At width 257, wiki-Vote improved by 15.6% and row-runs by 24.3%, with gains for both masks in every seed. The index metadata for wiki-Vote fell from 345,138 to 282,164 bytes (18.2%). This includes column IDs and segment descriptors and excludes the shared CSR destinations. With the same width and a different mask, the best row-segment launch regressed 12.7% on ca-HepTh and improved 9.2% on email-Eu-core. At width 128 all six masks favored the flat compact launch. Row segmentation is opt-in.

All 1,500 timed comparisons passed an FP64 sampled-dot reference cast to FP32 and changed-input replay. The maximum initial absolute error was 1.22e-4. SIMT entries used atol=3e-5 and rtol=2e-5. The shared Tensor Core computation used the same tolerances, with atol=6e-5 for widths above 512, and matched exactly across launch settings. The focused tests passed 144 FP16/BF16 GPU checks for raw and compressed columns, mixed and all-SIMT plans, both tail orders, odd feature width and pitched inputs with NaN padding. Independent review passed 504 planner comparisons and 72 Triton CPU interpreter checks. [GPU checks](correctness.txt)

## Nsight Systems

Each configuration traces 32 single-call graphs. For wiki-Vote at width 257, the SIMT node median went from 49.60 to 40.64 µs and its grid shrank from 24,653 to 10,617 blocks. The Tensor Core medians were 6.82 and 6.66 µs. On the row-runs mask the SIMT node median went from 25.63 to 19.30 µs. At width 128 on bcsstk17, the SIMT grid instead grew from 1,887 to 6,857 blocks and its median increased from 10.05 to 17.38 µs. The profiling measurements are separate from the batched timings. [Raw profiles and launch resources](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `e2d6932`. See the [panel-local key benchmark](../README.md) and [tail launch geometry sweep](../tail-geometry/) for the matrix fixtures.

```bash
export OMP_NUM_THREADS=2
for seed in 1 2 3; do
  for width in 128 257 513; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
      --minimum 64 --tail-rows --width "$width" --seed "$seed" --out "k$width-seed-$seed.csv"
  done
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-rows --width 257 --holdout --seed "$seed" --out "k257-holdout-seed-$seed.csv"
done
PYTHONPATH=src python results/rtx3080/sparse-sddmm/panel-local-keys/row-segments/check.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o k257-case4-row16-e4-w1 \
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-rows --width 257 --case 4 --profile row16-e4-w1
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace --format csv k257-case4-row16-e4-w1.nsys-rep
```

[Width 128](k128-seed-1.csv) · [Width 257](k257-seed-1.csv) · [Width 513](k513-seed-1.csv) · [Width 257 holdout](k257-holdout-seed-1.csv)

[Selective row reuse and fused SIMT queues](selective/)
