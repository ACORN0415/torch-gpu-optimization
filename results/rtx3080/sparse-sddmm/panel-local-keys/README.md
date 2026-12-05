# Panel-local key ordering for Tensor Core SDDMM

[한국어](README.ko.md)

`make_hybrid_plan(..., panel_columns=True)` ranks keys by frequency separately in each 16-row panel and groups them in sets of 16. Each selected Tensor Core tile stores the real key IDs and both execution paths write in the original CSR order. Query-row permutations and query-side tile groups remain available.

This frequency-based Triton experiment takes the panel-local idea from Zou et al.'s BSMR paper, which uses weighted similarity and its own TF32 CUDA kernels. The optional row permutation here is bipartite reverse Cuthill–McKee (RCM). [BSMR paper](https://doi.org/10.1007/s11227-026-08606-2) · [Authors' implementation](https://github.com/CX9898/BSMR-SDDMM)

## RTX 3080 results

Times are µs per call, pooled across three seeds and nine batches per seed. Each batch times two replays of a graph containing 16 SDDMM operations. Inputs are BF16 at K=128 and output is FP32. The table uses a minimum of 64 sampled cells per 16×16 tile.

| Mask | Compact SIMT | Natural | Global RCM | Panel | Row RCM + panel |
| --- | ---: | ---: | ---: | ---: | ---: |
| panel-mixed | 10.98 | 16.58 | 16.70 | 9.57 | 13.76 |
| bcsstk17 | 49.95 | 49.92 | 50.72 | 38.66 | 38.98 |
| ca-GrQc | 6.34 | 6.37 | 7.93 | 7.14 | 7.90 |
| p2p-Gnutella31 | 39.71 | 40.19 | 40.19 | 40.19 | 52.42 |
| wiki-Vote | 14.37 | 16.06 | 20.83 | 19.39 | 19.20 |

Panel-local keys sped up the synthetic mask by 12.8% versus the best prior path. At the same threshold, Tensor Core coverage on bcsstk17 grew from 66.5% to 85.9% and replay fell from 49.92 to 38.66 µs versus the strongest prior control. The other three real masks favored SIMT. At threshold 128, the best panel-local method on bcsstk17 took 54.69 µs and compact SIMT took 49.98 µs.

At threshold 64, bcsstk17 used 4,193 KiB for the natural plan, 3,819 KiB for the panel plan and 2,145 KiB for compact SIMT. Median CPU preparation was 26.79, 39.84 and 0.51 ms respectively, excluding GPU transfer. In all-tail cases the hybrid paths can run identical SIMT computation.

The synthetic mask has 4,096 rows and 8,192 columns. Each panel shares a random set of 16 keys and each row draws four extra keys. The real inputs are SuiteSparse bcsstk17 and SNAP ca-GrQc, p2p-Gnutella31 and wiki-Vote. All 180 timed combinations passed FP64 sampled-dot checks cast to FP32 and replay after changing the input. Maximum initial absolute error was 1.53e-5. Separate GPU checks cover odd feature width, FP16 and BF16, empty masks, padded key slots, query groups and legacy key groups. Independent review reconstructed 704 CPU plans. [Correctness log](correctness.txt)

## Nsight Systems

At bcsstk17 threshold 64, the Tensor Core and SIMT tail node medians were 21.18 and 30.85 µs for the natural plan and 25.12 and 14.67 µs for the panel plan. Compact edge SIMT used one node at 50.98 µs. Each trace captured 32 calls, separately from batched replay. [Profiles](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `e85609d`.

```bash
for minimum in 64 128; do
  for seed in 1 2 3; do
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
      --minimum "$minimum" --seed "$seed" --out "min$minimum-seed-$seed.csv"
  done
done
PYTHONPATH=src python results/rtx3080/sparse-sddmm/panel-local-keys/check.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o panel-profile \
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices --minimum 64 --case 1 --profile panel
```

[Threshold 64 seed 1](min64-seed-1.csv) · [Threshold 128 seed 1](min128-seed-1.csv)

[SIMT tail index compression and timing](compact-tail/)

[SIMT tail launch geometry sweep](tail-geometry/)

[SIMT feature splitting on non-power-of-two widths](tail-feature-split/)

[Direct use of row-pitched SDDMM features](feature-pitch/)

[Query reuse across SIMT row segments](row-segments/)
