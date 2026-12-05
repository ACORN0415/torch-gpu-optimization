# BF16 value storage for CSR attention

Fused attention reads BF16 V directly and computes the weighted sum in FP32. The materialized baseline uses the same FP32 probabilities and accumulates the CSR SpMM in FP32. Both paths return FP32. The same seeded BF16 V sample is stored as BF16 or widened exactly to FP32 before timing. The sampled mask and BF16 Q and K stay fixed within each phase. The default FP32 V generation remains available and uses a separate random sample.

The value-byte count measures resident V storage. The incremental warmed PyTorch CUDA allocation measures outputs and temporaries above resident inputs and prepared metadata. CUDA Graph timing measures GPU elapsed time with events. Eager timing measures synchronized wall time. V construction and widening occur before measurement.

Each pair compares the same kernel configuration with native BF16 and widened FP32 V. Medians pool three process pairs. Each process contributes 13 batches per method on cage12 and Gnutella, and four batches on Wiki-Vote. Each batch averages 12 calls. The table lists BF16 / widened FP32 timing in µs.

| Mask | Matched QK tile / warps / V tile / packing cutoff | CUDA Graph | Synchronized eager | Resident V (MiB) |
| --- | --- | ---: | ---: | ---: |
| cage12 | 64 / 2 / 64 / 32 | 377.51 / 457.98 | 385.92 / 474.09 | 15.90 / 31.79 |
| p2p-Gnutella31 | 64 / 2 / 64 / 32 | 69.12 / 88.41 | 101.39 / 105.20 | 7.64 / 15.28 |
| Wiki-Vote | 16 / 4 / 16 / 64 | 58.71 / 63.87 | 111.54 / 111.31 | 1.01 / 2.03 |

Both QK64 configurations improved Graph latency in all three process pairs, by 17.6% on cage12 and 21.8% on Gnutella using pooled medians. The matched Wiki-Vote QK16 path improved the pooled Graph median by 8.1%, with two wins in three process pairs and unusually high timings for both dtypes in phase 1. Its eager median was effectively flat. The other Wiki-Vote setting, QK32, was 6.9% slower in Graph. Measurements ran native BF16 first within each process pair.

All timed outputs were FP32 and passed the FP64-based reference check. The highest absolute error across fixtures, methods and phases was 7.16e-7. Resident V storage was halved. The matched fused methods had equal incremental peak tensor allocation for both dtypes because V was already resident during the measurement.

The CUDA Graph replay checks passed for FP32 and BF16 V across packed, online, parallel and compact-slot scheduling. The checks cover odd widths, empty and partial rows, the two-pass fallback and replay after changing inputs. Segmented CSR SpMM also passed with BF16 V in both atomic and deterministic modes. [Check log](check.log)

On cage12 with QK16, two warps, V tile 64 and a packing cutoff of 32, Nsight Systems captured one kernel per Graph replay for each dtype. Across 32 replays, the median kernel time was 408.22 µs with BF16 V and 537.68 µs with widened V. The trace recorded 96 and 155 registers per thread, respectively. [Profiles](profile/)

```bash
for phase in 1 2 3; do
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz wiki-Vote.txt.gz; do
    for dtype in bf16 widened-bf16; do
      python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-qk-sweep \
        --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
        --value-dtype "$dtype" --out "results/local/attention-bf16-v/$matrix/$phase/$dtype"
    done
  done
done
```
