# Grouped empty residual rows in hybrid SpMM

The fixed-mask plan divides the existing residual row IDs into nonempty and empty lists. Calculation CTAs visit nonempty rows. Fill CTAs write zeros for groups of up to 16 rows, with the same 64-column tiling as the calculation. Fill shares a kernel with the other work, including in the split variant where it shares the residual launch. The logical plan byte count is unchanged because each residual row ID still occurs once.

RTX 3080, FP16 inputs to the hybrid and same-FP16 CSR paths, FP32 output. The FP32 CSR controls use exactly converted values and features. All paths use matching masks and inputs. Pooled warm Graph and synchronized eager medians use 120 batches across three processes, averaging 12 calls per batch. The environment sidecars report grouping plus a full plan upload, outside timed execution.

| Mask | Empty residual rows | Single 2-warp Graph, original → grouped | Split 4/1 Graph, original → grouped | FP32 CSR with grouped fill Graph |
| --- | ---: | ---: | ---: | ---: |
| ca-GrQc | 20,955 | 52.39 → 26.58 µs | 33.79 → 26.02 µs | 25.86 µs |
| ca-HepTh | 58,869 | 131.33 → 51.88 µs | 73.77 → 43.85 µs | 43.26 µs |
| bcsstk17 | 0 | 20.18 → 20.22 µs | 27.56 → 26.97 µs | 54.02 µs |

Grouping reduced the single-kernel Graph median by 49.3% on ca-GrQc and 60.5% on ca-HepTh. The FP32 grouped CSR control still had the lowest Graph median on both. On ca-HepTh the fastest grouped hybrid eager path reached 76.09 µs, from 139.86 µs for the best original single compact path, and the grouped FP32 CSR control reached 69.00 µs. bcsstk17 has no empty residual rows and the single-kernel configurations use the same grid and kernel.

Nsight Systems captured 32 ca-HepTh Graph calls per path. The split residual grid fell from 68,607 to 13,418 CTAs and the residual kernel median fell from 79.22 to 40.84 µs. The split retained two launches. The grouped FP32 CSR control used one kernel at 43.87 µs median. [Kernel summaries](profile/)

The maximum absolute error against PyTorch CSR was 1.34e-5. FP16/BF16 Graph replay checks used width 67 and covered both mixed tiled/nonempty/empty rows and a fully empty matrix. The checks changed the dense input and poisoned output before replay.

```sh
for phase in 1 2 3; do
  for matrix in ca-GrQc.txt.gz ca-HepTh.txt.gz bcsstk17.tar.gz; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --fill-sweep --matrix "results/local/spmm-matrices/$matrix" \
      --width 64 --phase "$phase" --out "results/local/spmm-fill-hybrid/$matrix-v64-$phase"
  done
done
```
