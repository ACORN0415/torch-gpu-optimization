# Fused CSR attention value aggregation

The degree-dispatch kernel computes scaled sampled dot products and row softmax, then reduces the weighted values directly into the FP32 output. The comparator uses the same degree plan and Q/K inputs, writes FP32 probabilities, and calls natural-order CSR SpMM. Both return all query rows in original order. The fused path clears the output separately on masks with empty rows. Wide tiles fall back to materialized probabilities and CSR SpMM, and the benchmark excludes such configurations.

RTX 3080, BF16 Q/K width 64, FP32 V width 64. Values are pooled medians in µs across three processes with 12 samples per method and clock per process. Graph timings use CUDA events; eager timings use synchronized wall time. Timings exclude compilation and fixed-mask plan preparation.

| Mask | Graph separate → fused | Eager separate → fused | Peak allocated bytes separate → fused |
| --- | ---: | ---: | ---: |
| Synthetic | 25.00 → 20.99 | 134.07 → 71.77 | 1,171,456 → 1,048,576 |
| cage12 | 732.54 → 694.14 | 740.90 → 696.57 | 41,673,216 → 33,338,368 |
| p2p-Gnutella31 | 168.28 → 121.90 | 184.59 → 133.91 | 17,369,088 → 16,777,216 |

On these fixtures the fusion cut Graph latency by 5.2–27.6% and eager latency by 6.0–46.5% versus the measured natural-order pipeline. Incremental PyTorch peak allocation excludes reusable plans and input buffers and reflects allocator rounding. The tuned active-row SpMM is a separate comparator for future matching on masks with many empty rows.

The largest measured absolute error was 7.16e-7 against FP64 weighted accumulation using reference FP32 probabilities. Separate checks cover CUDA Graph replay after changing K and V, odd widths, mixed and all-empty rows, zero-width values, and the wide-tile fallback.

Nsight Systems captured 32 Gnutella calls per path. Both used two kernels per call. The materialized pipeline spent 46.45 µs median on probabilities and 123.37 µs on SpMM. Fusion spent 21.25 µs on output initialization and 100.59 µs on attention. The median sums of GPU kernel durations were 169.80 and 121.89 µs, respectively. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention --phase "$phase" --out "results/local/sddmm-attention/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" --out "results/local/sddmm-attention/$matrix-$phase"
  done
done
```
