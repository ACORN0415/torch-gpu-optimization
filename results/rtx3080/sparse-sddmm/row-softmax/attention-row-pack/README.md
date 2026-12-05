# Multiple short rows per CTA for fused CSR attention

The optional packed schedule assigns two or four independent query rows to each CTA in degree bands up to 16. The CTA computes row-wise sampled dots, softmax and weighted value sums. The final CTA in a band masks unused row slots. Longer rows continue to use one CTA each and the empty-row fill shares the same launch. The operator uses the same fixed CSR mask and row plans, and still writes FP32 output in query order.

RTX 3080, BF16 Q/K and FP32 V, all widths 64. Warm Graph event and synchronized eager timings pool 60 batches from three processes. Each batch averages 12 calls. Plan preparation and compilation are excluded. The same run includes same-V same-warp controls, full degree splits, and both SpMM controls.

Each pair gives Graph / eager latency in µs. The packed and split columns use the lowest pooled Graph median in their respective family. The single-row control uses the same warp count and V tile as the selected packed configuration.

| Mask | Packed settings | Packed | Same settings, one row per CTA | Degree split |
| --- | ---: | ---: | ---: | ---: |
| Gnutella | 4 rows, 2 warps, V64 | 87.25 / 100.52 | 119.38 / 127.89 | 90.62 / 123.35 (boundary 16) |
| cage12 | 4 rows, 2 warps, V64 | 469.33 / 481.94 | 494.97 / 506.80 | 475.13 / 487.75 (boundary 32) |
| email-Eu-core | 4 rows, 4 warps, V16 | 22.65 / 97.64 | 24.11 / 82.20 | 20.74 / 120.63 (boundary 64, V16) |

Gnutella packing cut Graph time by 3.7% and eager by 18.5% against the Graph-selected split. The best ordinary one-row kernel there used one warp and took 103.42 / 110.95 µs. On cage12 the pooled Graph and eager differences from the split were about 1.2%, and the order varied by process. On email the split still led Graph, and the one-row four-warp V16 control was faster in eager. The settings remain explicit.

The packed bands cover 16,164 of 16,387 active rows on Gnutella, 77,684 of 130,228 on cage12, and 385 of 868 on email. Counting empty-row fill, four-row packing shrank the CTA grids from 19,275 to 7,154, 130,228 to 71,965, and 877 to 589, respectively. These grids use identical plans with no added GPU metadata. Graph replay with changed V passed for mixed degrees, uneven groups, empty rows, and odd QK and V widths. The measured maximum absolute error against FP64 accumulation with FP32 probabilities was 7.16e-7.

Nsight Systems recorded 32 Graph replays per method with one kernel per packed call. On Gnutella, median summed kernel time was 85.01 µs packed, 88.25 µs with the degree split, and 127.04 µs for the matched one-row kernel. The packed and matched kernels both used 64 threads per CTA. Their launch grids were 7,154 and 19,275 CTAs. [Trace summaries and launch geometry](profile/)

```sh
for phase in 1 2 3; do
  for matrix in p2p-Gnutella31.txt.gz cage12.tar.gz email-Eu-core.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-pack-sweep --attention-split-sweep \
      --attention-tile-sweep --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/sddmm-attention-row-pack/$matrix-$phase"
  done
done
```
