# Grouping CSR rows by shared neighbors for Tensor Core SpMM

The planner orders candidate rows by their most frequent neighboring column. It greedily builds disjoint groups of up to 16 rows and 64 distinct columns. Groups must have at least 256 entries in the standard configuration or 128 in the low-threshold configuration. The CUDA kernel gathers current values by their original edge offsets and writes each row directly to its original output position. Nonqualifying rows run through the existing SIMT routine. No input or output permutation runs at inference time.

RTX 3080, FP16 CSR values and dense inputs, FP32 accumulation and output, width 64. Every schedule uses the same CSR mask and operands. Each Graph event and synchronized eager timing batch averages 12 calls, with 42 batches per method and clock across three processes. Plan preparation and upload are measured separately.

Pooled medians in µs. The low-threshold plan was used for the coverage, latency and plan-size columns.

| Mask | Natural → grouped Tensor Core coverage | Natural → grouped Graph | Same-FP16 CSR Graph | Grouped eager | Grouped plan bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 1.53% → 96.92% | 50.35 → 26.62 | 51.24 | 68.90 | 6,207,964 |
| cage12 | 0% → 0.02% | 429.22 → 429.69 | 429.78 | 439.06 | 534,028 |
| ca-GrQc | 0% → 21.01% | 62.84 → 62.12 | 62.89 | 72.11 | 209,712 |
| email-Eu-core | 0% → 0.55% | 12.93 → 11.82 | 12.67 | 64.90 | 8,412 |

On bcsstk17, grouped Graph latency fell 47.1% from natural windows and 48.0% from the same-FP16 CSR path. The grouped method led both controls in all three processes. The same-FP16 CSR eager median was 68.78 µs. Grouping and uploading took 169.6 ms median, and the 6.21 MB plan was larger than the 104 KB natural-window plan. The standard grouped threshold covered 84.7% of entries, at 29.23 µs Graph and 5.05 MB plan storage.

The other masks illustrate coverage and locality limits. The FP32 two-warp CSR control led Graph on cage12 and ca-GrQc. On email, only one group qualified at the lower threshold and the Graph winner varied by process. The grouping and upload cost on cage12 reached 840 ms median for the low threshold.

Nsight Systems captured 32 bcsstk17 Graph replays per method. Each used one launch. Median kernel duration was 50.46 µs for natural windows and 22.79 µs for the low-threshold grouped plan. The maximum absolute error against PyTorch CSR was 1.53e-5. FP16/BF16 CUDA Graph replay covered scattered output rows, partial windows, empty rows and output width 67 after changing both inputs. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  for matrix in bcsstk17.tar.gz cage12.tar.gz ca-GrQc.txt.gz email-Eu-core.txt.gz; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --matrix "results/local/spmm-matrices/$matrix" \
      --phase "$phase" --out "results/local/spmm-cluster/$matrix-$phase"
  done
done
```
