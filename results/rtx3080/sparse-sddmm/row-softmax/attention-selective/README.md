# Selective parallel edge splitting for CSR attention

The new optional cutoff selects which degree bands use parallel edge tiles and the merge kernel. Bands above the edge tile and at or below the cutoff use serial online softmax in the first kernel. Groups below the edge tile retain the previous short-row path. The workspace contains only the slots of the split suffix of the existing degree plan.

RTX 3080, BF16 Q/K and FP32 V, all widths 64. Same-edge comparisons preserve QK tile 32, V handling and the row plans. Warm CUDA Graph timings include the merge. The synchronized eager timings also include dispatch and workspace allocation. Three independent processes used 12 calls per timing batch.

Wiki-Vote medians pool 54 batches per method and clock.

| Edge tile | Split above | Split rows | Workspace bytes | Graph µs | Eager µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 | 32 | 806 | 928,224 | 38.95 | 131.67 |
| 32 | 64 | 420 | 724,416 | 39.03 | 131.82 |
| 32 | 128 | 158 | 447,744 | 37.12 | 133.83 |
| 32 | 256 | 40 | 198,528 | 38.10 | 133.68 |
| 64 | 256 | 40 | 99,264 | 38.39 | 133.99 |

Keeping the edge tile at 32 and moving the cutoff from 32 to 128 cut workspace by 51.8% and pooled Graph latency by 4.7%. It improved Graph in two of three processes. Peak incremental PyTorch allocation dropped from 3,052,544 to 2,572,288 bytes, including the output and allocator rounding. Edge tile 64 at cutoff 256 used 89.3% less workspace than the original tile-32 split and had a similar Graph median. The fastest single-kernel online path measured 49.79 µs Graph and 102.51 µs eager for its 64-edge configuration. The selective split remains an explicit Graph-oriented option.

On email-Eu-core (81 batches per method and clock), the best selective Graph and best online Graph medians both rounded to 17.24 µs. The default fused attention led eager at 84.49 µs. Across both masks and all configurations the maximum absolute error was 5.96e-7. Replay tests with cutoffs 64 and 128 covered mixed serial and parallel rows, changed inputs, odd widths, empty rows and large finite V.

Nsight Systems captured 32 Graph replays per configuration. On Wiki-Vote with the 32-edge tile, restricting the split above 128 shrank the merge grid from 806 CTAs to 158 and its median from 3.10 to 2.27 µs. The median sum of the two kernels fell from 37.70 to 35.33 µs. The 64-edge tile above 256 merged 40 rows in 1.92 µs and had a median kernel sum of 37.46 µs. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  for matrix in wiki-Vote.txt.gz email-Eu-core.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-parallel-sweep \
      --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/sddmm-attention-selective/$matrix-$phase"
  done
done
```
