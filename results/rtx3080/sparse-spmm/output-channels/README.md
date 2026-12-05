# Output channel tiling for hybrid CSR SpMM

The optional channel width changes the Tensor Core, residual and grouped zero branches together. The CSR pattern, compact gather map, row plan and output shape stay fixed. The kernel supports channel tiles of 16, 32, 64 and 128, with 64 the default.

RTX 3080, FP16 weights and dense features with FP32 output. Warm Graph event and synchronized eager medians pool 156 batches per method and clock across three processes, with 12 calls per batch. Preparation and compilation are outside the timing.

| Input | Warps | Graph N16 | Graph N32 | Graph N64 | Graph N128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| bcsstk17, width 67 | 2 | 38.36 | 36.61 | 41.42 | 40.11 |
| bcsstk17, width 67 | 4 | 42.58 | 36.52 | 40.45 | 38.91 |
| bcsstk17, width 128 | 2 | 48.98 | 34.56 | 30.03 | 33.20 |
| bcsstk17, width 128 | 4 | 52.65 | 36.35 | 30.64 | 30.16 |
| ca-HepTh, width 67 | 2 | 123.48 | 91.73 | 97.79 | 75.78 |
| ca-HepTh, width 67 | 4 | 161.45 | 106.33 | 87.47 | 76.37 |

All times are µs. On bcsstk17 width 67, four warps and a 32-column tile cut Graph latency by 9.7% against four warps and a 64-column tile, and won each process. The best eager result was two warps with 32 columns at 73.54 µs. At bcsstk17 width 128, two warps with 64 columns had the lowest pooled Graph median, while a 128-column tile had the lowest eager median. The ca-HepTh width-67 two-warp hybrid improved 22.5% using 128 columns against 64. Its best Graph control remained grouped FP32 CSR at 62.37 µs. The standalone CSR controls use 64-column tiles. Neither memory layout nor resident plan size changes across the channel sweep.

Nsight Systems captured 32 width-67 Graph replays per path, one kernel each. At four warps on bcsstk17, the N32 kernel took 38.21 µs versus 43.08 µs for N64, with 44 versus 56 registers per thread. At two warps on ca-HepTh, N128 took 82.30 µs versus 104.93 µs for N64 and halved the channel grid. [Kernel summaries](profile/)

Maximum absolute error against PyTorch CSR was 1.53e-5. Separate CUDA Graph replay passed for 16-, 32- and 128-column tiles at output width 137 after changing inputs and poisoning the output. The checks covered FP16 and BF16 with disjoint output regions for Tensor Core, nonempty residual and empty rows written by two sequential launches.

```sh
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 67' 'bcsstk17.tar.gz 128' 'ca-HepTh.txt.gz 67'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --channel-sweep --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-channel/$matrix-v$width-$phase"
  done
done
```
