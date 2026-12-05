# Independent launch geometry for SDDMM tail queues

[한국어](README.ko.md)

`sampled_dot_hybrid` can tune the row-segment queue through `tail_segment_edges_per_program` and `tail_segment_num_warps`. Omitted values inherit the flat queue settings. The fused grid can use a different number of edges for each queue but its CTAs share one warp count. Separate launches can have different warp counts. Each launch variant reuses the same plan, row and column encoding and CSR destinations.

## RTX 3080 results

Selective methods use one compressed plan with minimum row run 8 and segment cap 32. Inputs are BF16, outputs FP32, and the Tensor Core threshold is 64 with CSR-order tails. Measurements pool 27 batches across three seeds, with two replays of a 16-call CUDA Graph in each batch. `f8w2-s4w1` means the flat queue has eight edges and two warps per CTA, and the segment queue processes four edges per iteration with one warp.

The table gives pooled medians in µs from a focused rerun on different seeds than the 17-configuration sweep. The two selective columns use the same plan for each row and report the fastest measured launches with shared or independent settings.

| Width | Mask | Flat | All row segments | Selective, shared settings | Selective, independent settings |
| ---: | --- | ---: | ---: | ---: | ---: |
| 128 | wiki-Vote | 16.42 | 20.03 | 17.89 | 17.12 |
| 257 | wiki-Vote | 66.21 | 59.14 | 58.82 | 55.42 |
| 257 | row-imbalanced | 48.13 | 27.26 | 27.46 | 26.82 |
| 513 | bcsstk17 | 260.06 | 251.68 | 255.78 | 254.72 |
| 513 | wiki-Vote | 135.90 | 125.57 | 99.04 | 108.96 |

At width 257, fused F4 W1 / S8 W1 improved the row-imbalanced workload from 27.46 to 26.82 µs (2.3%) against the same fusion with four edges in both queues. The three seed medians improved by 0.57–0.64 µs. The same configuration gave the lowest pooled median among selective launches on wiki-Vote at width 257, with a 5.8% reduction against the fastest shared configuration. That graph showed large timing variation, including a slower independent median than the fastest shared configuration in one seed. At width 128 the fastest flat control on wiki-Vote remained faster than both selective configurations. At width 513 the shared configuration led on the same mask. These controls measure when the extra launch options matter.

All 1,173 sweep combinations and 138 focused comparisons passed the FP64 reference and changed-input CUDA Graph checks. The sweep maximum absolute error was 1.22e-4. The separate 96-case GPU test covered FP16/BF16, unequal geometry with both packed and gapped plans, NaN pitch padding, exact fused-to-separate output and single-queue fallback. Independent review passed 32 fused CPU-interpreted kernels and 48 host dispatch cases. [GPU checks](correctness.txt)

## Nsight Systems

Each trace contains 32 single-call graph replays. For wiki-Vote at width 128, changing the segment iterations from eight edges to sixteen reduced the fused SIMT median from 14.78 to 14.45 µs with the same 4,864 CTAs. The flat control used 3,082 CTAs and measured 13.66 µs. At width 257, the wiki-Vote fused F4 W1 / S8 W1 node measured 38.67 µs. The best shared configuration in the focused timing launched two separate nodes with 6.46 and 34.43 µs medians. On row-imbalanced at width 257, the isolated fused SIMT node measured 25.75 µs with shared settings and 26.05 µs with independent settings. That trace did not reproduce the small batch-replay gain. [Node timings and launch resources](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `5d617ac`. See the [selective row experiment](../README.md) for the matrix fixtures.

```bash
export OMP_NUM_THREADS=2
methods=(compact-e4-w1 compact-padded-e4-w1 compact-e16-w2 compact-e32-w4
         row16-e4-w1 row32-e4-w1 row32-e16-w2 min8-e4-w1 min8-e32-w4
         fused8-e4-w1 fused8-e8-w2 fused-f4w1-s8w1 fused-f8w2-s16w2
         split-f8w1-s4w1 split-f8w2-s4w1 split-f16w2-s4w1 split-f32w4-s16w2)
for seed in 1 2 3; do
  for width in 128 257 513; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
      --minimum 64 --tail-queue-geometry --width "$width" --seed "$seed" \
      --out "k$width-seed-$seed.csv" --methods "${methods[@]}"
  done
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-queue-geometry --holdout --width 257 --seed "$seed" \
    --out "k257-holdout-seed-$seed.csv" --methods "${methods[@]}"
done
mkdir -p focus
for spec in 128:4 257:4 257:6 513:1 513:4; do
  IFS=: read -r width case <<< "$spec"
  if test "$width" -eq 128; then
    methods=(compact-e32-w4 row32-e16-w2 min8-e32-w4 fused8-e8-w2
             fused-f8w2-s16w2 split-f32w4-s16w2)
  else
    methods=(compact-e4-w1 compact-padded-e4-w1 row16-e4-w1 row32-e4-w1 min8-e4-w1 fused8-e4-w1
             fused-f4w1-s8w1 split-f8w1-s4w1 split-f8w2-s4w1 split-f16w2-s4w1)
  fi
  for seed in 4 5 6; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
      --minimum 64 --tail-queue-geometry --width "$width" --case "$case" --seed "$seed" \
      --out "focus/k$width-case$case-seed-$seed.csv" --methods "${methods[@]}"
  done
done
PYTHONPATH=src python results/rtx3080/sparse-sddmm/panel-local-keys/row-segments/selective/queue-geometry/check.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o k128-case4-fused-f8w2-s16w2 \
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-queue-geometry --width 128 --case 4 --profile fused-f8w2-s16w2
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace --format csv k128-case4-fused-f8w2-s16w2.nsys-rep
```

[Width 128](k128-seed-1.csv) · [Width 257](k257-seed-1.csv) · [Width 513](k513-seed-1.csv) · [Focused reruns](focus/)
