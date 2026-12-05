# Selective SIMT row reuse in hybrid SDDMM

[한국어](README.ko.md)

`make_hybrid_plan(..., tail_row_segment_size=32, tail_row_min_run=8)` sends consecutive same-row runs of at least eight edges to bounded row segments. Shorter runs share a flat edge queue. The two queues cover the original SIMT edges and use the original CSR destinations. Where the plan already has a destination map, the short queue is packed first and the columns and destinations are reordered together. For an all-SIMT plan, packed short-edge position indices preserve implicit destinations. The column, row and short-position vectors can use the existing compact integer formats.

`sampled_dot_hybrid(..., tail_fuse_queues=True)` uses one grid for both queues. Each CTA executes either a flat tile or a row segment. Separate launches can specialize resource use for each queue. A plan with only one queue uses its ordinary kernel.

## RTX 3080 results

All launches for each matrix use matching BF16 feature values, FP32 output, CSR tail order and the same Tensor Core work (threshold 64). Selective variants cap segments at 32 edges and sweep minimum run lengths of 4, 8, 16 and 32. Flat tiles and row segments share the listed edges-per-iteration and warps-per-block geometry. Published latencies are pooled medians of 27 batches from three seeds. Each batch replays a 16-call CUDA Graph twice. The additional synthetic row-imbalanced fixture samples sorted columns from 8,192 keys for 4,096 rows with repeating degrees 1, 1, 2, 2, 2, 4, 4, 8, 16 and 128.

The full sweep evaluated 49 methods per input. Large inputs showed wide batch-to-batch timing variation in that sweep. The table uses a separate 10-method rerun at E4 W1 with three new seeds. Both selective columns require a plan that uses both queues. Units are µs.

| Width | Mask | Flat | All row segments | Selective, separate launches | Selective, fused |
| ---: | --- | ---: | ---: | ---: | ---: |
| 257 | wiki-Vote | 52.86 | 44.51 | 44.26 | 42.11 |
| 257 | row-imbalanced | 33.09 | 27.20 | 29.28 | 27.04 |
| 257 | p2p-Gnutella31 | 94.62 | 93.50 | 99.10 | 96.48 |
| 513 | bcsstk17 | 166.98 | 162.78 | 167.87 | 158.30 |
| 513 | wiki-Vote | 99.47 | 74.69 | 78.27 | 75.62 |

At width 257, wiki-Vote's fused minimum-eight plan reduced latency by 20.3% versus the flat path, 5.4% versus the fastest all-segment plan and 4.9% versus separate launches of the same plan. It beat those controls in each focused seed. The tail index metadata fell from 345,138 bytes for flat and 282,164 bytes for all segments to 240,516 bytes (30.3% and 14.8% savings). For width 513 on the same mask, all-segment execution was slightly faster than the best fused plan in the rerun. At width 128 the full sweep favored the flat kernel on all seven masks when comparing with plans that actually use both queues.

All 3,381 full-sweep entries and 420 focused entries passed the FP64-reference and changed-input CUDA Graph checks. Initial maximum absolute error in the full sweep was 1.22e-4, within the combined tolerance. Mixed GPU tests covered FP16 and BF16, both tail orders, packed and indirect queues, multiple edge tile widths and 320 comparisons in total. Independent review confirmed exactly-once CSR coverage and matched fused versus split output bit for bit across 48 CPU-interpreted Triton launches. [GPU checks](correctness.txt)

## Nsight Systems

Each trace contains 32 single-call graph replays. At width 257 on wiki-Vote, the minimum-eight plan used 2,189 flat and 3,769 segmented blocks. Separate SIMT node medians were 5.57 and 30.35 µs. The fused node covered all 5,958 blocks in one launch and took 34.53 µs. The all-segment control used 10,617 blocks and measured 37.44 µs. The segment-only and fused kernels used 72 and 96 registers per thread, respectively. On the gapped row-imbalanced fixture at width 257, the separate node medians were 7.42 and 20.26 µs and the fused median was 25.53 µs. Node-level traces were measured separately from batch replay. [Raw profiles and launch resources](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, kernel source `768efe0` and focused benchmark source `88e9e0a`. See the [row-segment experiment](../README.md) and [panel-local key experiment](../../README.md) for the other matrices.

```bash
export OMP_NUM_THREADS=2
for seed in 1 2 3; do
  for width in 128 257 513; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
      --minimum 64 --tail-selective --width "$width" --seed "$seed" --out "k$width-seed-$seed.csv"
  done
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-selective --width 257 --holdout --seed "$seed" --out "k257-holdout-seed-$seed.csv"
done
mkdir -p focus
for width in 257 513; do
  for seed in 4 5 6; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
      --minimum 64 --tail-selective --width "$width" --seed "$seed" --out "focus/k$width-seed-$seed.csv" --methods \
      compact-e4-w1 compact-padded-e4-w1 row16-e4-w1 row32-e4-w1 \
      min4-e4-w1 fused4-e4-w1 min8-e4-w1 fused8-e4-w1 min16-e4-w1 fused16-e4-w1
  done
done
PYTHONPATH=src python results/rtx3080/sparse-sddmm/panel-local-keys/row-segments/selective/check.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o k257-case4-fused8-e4-w1 \
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-selective --width 257 --case 4 --profile fused8-e4-w1
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace --format csv k257-case4-fused8-e4-w1.nsys-rep
```

[Width 128](k128-seed-1.csv) · [Width 257](k257-seed-1.csv) · [Width 513](k513-seed-1.csv) · [Width 257 holdouts](k257-holdout-seed-1.csv) · [Focused reruns](focus/)

[Independent launch geometry for the two SIMT queues](queue-geometry/)
