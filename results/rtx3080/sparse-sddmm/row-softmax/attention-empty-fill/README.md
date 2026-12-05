# CSR attention with empty-row initialization in the same launch

The grid assigns one CTA to each active row and appends CTAs that write zeros only to empty rows. The latter reuse the CSR SpMM fill routine. The empty-row plan is optional and must match the fixed CSR mask. The existing path with a separate full-output clear is available without the additional plan.

RTX 3080, BF16 Q/K and FP32 V, all widths 64. Warm CUDA Graph event and synchronized eager wall latency are pooled medians from three processes with 12 samples per path and clock per process. The paths use the same CSR mask and tensors. Both materialized paths use the same probability kernel. Natural SpMM uses its four-warp default, while the active-row comparator uses the two-warp configuration with fused empty-row writes and the same active-row ordering as attention. These two SpMM configurations differ in both scheduling and warp count.

Each cell gives Graph / eager latency in µs.

| Mask | Probabilities + natural SpMM | Probabilities + active SpMM | Attention + full clear | Attention + fused empty writes |
| --- | ---: | ---: | ---: | ---: |
| cage12 | 731.39 / 742.73 | 706.94 / 709.96 | 692.99 / 694.73 | 691.29 / 690.06 |
| p2p-Gnutella31 | 168.45 / 181.42 | 111.45 / 149.28 | 121.77 / 132.99 | 114.01 / 122.21 |

On Gnutella, fusing the empty stores reduced Graph latency 6.4% and eager latency 8.1% relative to attention with a separate clear. Compared with the active-row SpMM pipeline, fused attention was 2.3% slower in Graph and 18.1% faster in eager. It saved 591,872 bytes of incremental peak PyTorch allocation against both materialized paths. The fused empty writes and active SpMM share an additional 184,796-byte empty-row plan, excluded from those peaks. Cage12 has no empty rows and both attention options run the same kernel.

Maximum output error against the reference was 7.16e-7. CUDA Graph replay after changing the inputs passed for mixed and all-empty masks, odd value widths, and the wide-tile fallback. The all-empty test covers partial row and column tiles.

Nsight Systems traced 32 Gnutella calls per mode. Fused empty writes reduced attention from two kernels to one. Median sums of GPU kernel durations were 113.70 µs for fused empty writes, 122.37 µs for attention with separate clear, and 112.33 µs for probabilities plus active SpMM. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" --out "results/local/sddmm-attention-fill/$matrix-$phase"
  done
done
```
