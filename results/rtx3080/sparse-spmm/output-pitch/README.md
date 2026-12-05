# Aligned output rows for hybrid CSR SpMM

The optional output alignment returns a logical FP32 tensor backed by rows padded to a multiple of 16 or 32 elements. Tensor Core, residual CSR and empty-row stores use the same physical stride and mask against the logical width. Padding is outside the returned view and is left undefined. Consumers can use the noncontiguous tensor directly or materialize a contiguous copy.

RTX 3080, contiguous FP16 operands, fixed compact CSR plan and small final channel tiles. Matched comparisons keep these choices and the warp and tile sizes fixed. Graph and synchronized eager timings pool 222 batches from three processes with 12 calls per batch. The copy path includes GPU materialization during Graph replay. PyTorch row sum represents a strided consumer; the comparison does not characterize other consumers.

Each latency cell is Graph / eager in µs. Rows use the listed fixed configuration for every alignment.

| Input | Warps × tile | Contiguous | Align 16 | Align 32 |
| --- | ---: | ---: | ---: | ---: |
| bcsstk17, width 67 | 4 × 64 | 31.57 / 80.35 | 31.48 / 90.96 | 31.57 / 88.93 |
| bcsstk17, width 137 | 2 × 128 | 49.07 / 82.69 | 48.47 / 91.64 | 48.38 / 91.09 |
| ca-HepTh, width 67 | 2 × 128 | 75.69 / 87.84 | 78.17 / 95.25 | 78.76 / 94.33 |

The 32-element alignment cut the bcsstk17 width-137 Graph median by 1.4%, with the same sign in each process. The output backing grew from 6,013,752 to 7,023,360 bytes. The width-67 bcsstk17 change was small and the per-process direction varied. All padded eager paths were slower than their matched unpadded paths.

On bcsstk17 width 67 at four warps and a 64-column main tile, materializing the padded result as contiguous increased Graph latency from 31.57 to 39.68 µs and eager from 80.35 to 118.36 µs. With PyTorch row sum, padded vs contiguous was 39.51 vs 39.25 µs Graph, and 119.21 vs 110.56 µs eager. The other tested inputs also lost with both a copy and this downstream reduction. The default output is contiguous.

Nsight Systems captured 32 bcsstk17 width-67 Graph replays per path. Contiguous and padded SpMM used one kernel at 31.73 and 32.00 µs median. The copy-inclusive path added a materialization kernel with median 7.87 µs. [Kernel summaries](profile/)

The maximum absolute error was 1.91e-5 for SpMM and 9.16e-5 after the row sum against PyTorch CSR and its row sum. FP16/BF16 Graph replay verified stride, mixed/all-empty inputs, split and fused launches and preservation of poisoned padding.

```sh
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 67' 'bcsstk17.tar.gz 137' 'ca-HepTh.txt.gz 67'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --output-pitch-sweep --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-output-pitch/$matrix-v$width-$phase"
  done
done
```
