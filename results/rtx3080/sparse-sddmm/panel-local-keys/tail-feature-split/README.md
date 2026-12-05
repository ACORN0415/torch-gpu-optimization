# Splitting the feature axis in hybrid SDDMM tails

[한국어](README.ko.md)

`sampled_dot_hybrid(..., tail_split_features=True)` handles a non-power-of-two feature width as a power-of-two prefix and a shorter suffix in one SIMT launch. For width 257 it reduces 256 + 1 features instead of creating a 512-lane tile. Both sums and their final addition use FP32. A different reduction order can change FP32 rounding. Power-of-two widths use the same kernel specialization. The Tensor Core path, CSR order, compressed index plan and output allocation are shared by both variants.

## RTX 3080 results

Latency in µs is the pooled median of 27 batches across three processes with different seeds. Each batch replays a 16-call graph twice. Comparisons use BF16 features, FP32 output, the same compressed CSR-order tail plan and a threshold of 64 edges per Tensor Core tile. The names E and W count edges and warps per block, respectively.

| Width | Mask | E32 W4 padded → split | Fastest padded → fastest split |
| ---: | --- | ---: | ---: |
| 256 | bcsstk17 | 56.28 → 55.97 | 55.26 → 55.36 (E16 W2) |
| 257 | bcsstk17 | 161.73 → 127.94 | 81.89 → 81.60 (E4 W1) |
| 257 | p2p-Gnutella31 | 302.14 → 217.41 | 95.74 → 95.14 (E4 W1) |
| 383 | ca-HepTh, holdout | 102.91 → 115.84 | 36.90 → 38.94 (E4 W1) |
| 383 | email-Eu-core, holdout | 37.28 → 42.82 | 17.44 → 18.88 (E4 W1) |
| 513 | bcsstk17 | 296.00 → 223.58 | 141.37 → 138.11 (E4 W1) |
| 513 | p2p-Gnutella31 | 741.15 → 437.54 | 206.59 → 206.43 (E4 W1) |

E32 W4 improved by 19.5–28.0% at width 257 and 24.5–44.1% at width 513 across the five masks. Tuning the launch geometry helps more at those widths. E4 W1 remained fastest among the measured hybrid launches for both layouts. Comparing the fastest launches, the largest gain was 2.3% on bcsstk17 at width 513. Both width-383 holdouts were slower with splitting even after tuning (5.5% and 8.3%). Feature splitting is opt-in.

All 816 timings passed the FP64 reference rounded to FP32 and replay after input changes. The largest initial absolute error across the measured methods was 1.22e-4, within the combined relative and absolute tolerances. For width 513 bcsstk17, one near-zero entry exceeded the original absolute tolerance by roughly 6.2e-6 in the shared Tensor Core path. Every hybrid launch produced the same value at that position. The benchmark checks the Tensor Core output bit-for-bit across launch settings, with an absolute tolerance of 6e-5 against FP64 for widths above 512 and 3e-5 for narrower widths. SIMT always uses 3e-5, and both use rtol=2e-5. A separate GPU test covered 288 FP16/BF16 combinations, exact power-of-two parity and suffix-only input changes during graph replay. Independent review checked every width from 1 through 1024 and ran 288 CPU-interpreted Triton launches. [GPU checks](correctness.txt)

## Nsight Systems

Each trace contains 32 single-call CUDA Graph replays. At width 257 on p2p-Gnutella31, E32 W4 kept the same grid of 4,622 blocks and reduced the SIMT median from 307.20 to 217.04 µs and registers per thread from 206 to 145. At width 513 the same schedule went from 734.51 to 443.39 µs with 255 registers per thread in both modes. The faster E4 W1 schedule at width 513 on bcsstk17 reduced the SIMT median from 51.24 to 48.80 µs and registers from 153 to 128, while its two Tensor Core medians were 97.18 and 97.16 µs. These launch resources and node timings come from the traces, separately from the latency table. [Profiles](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, benchmark source `b730182`. See [panel fixtures](../README.md) and the [launch geometry sweep](../tail-geometry/) for the datasets and holdouts.

```bash
export OMP_NUM_THREADS=2
for seed in 1 2 3; do
  for width in 256 257 513; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
      --minimum 64 --tail-features --width "$width" --seed "$seed" --out "k$width-seed-$seed.csv"
  done
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-features --holdout --width 383 --seed "$seed" --out "k383-holdout-seed-$seed.csv"
done
PYTHONPATH=src python results/rtx3080/sparse-sddmm/panel-local-keys/tail-feature-split/check.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o k513-case3-split-e32-w4 \
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-features --width 513 --case 3 --profile split-e32-w4
nsys stats --report cuda_gpu_kern_sum,cuda_gpu_trace --format csv k513-case3-split-e32-w4.nsys-rep
```

[Width 256](k256-seed-1.csv) · [Width 257](k257-seed-1.csv) · [Width 513](k513-seed-1.csv) · [Width 383 holdouts](k383-holdout-seed-1.csv)
