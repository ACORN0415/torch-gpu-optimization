# Single-launch CSR sampled dot product and softmax

The Triton kernel uses the same degree-bucketed row plan and tile sizes as the multi-launch kernel. Each CTA selects a tile size using the bucket boundaries and writes probabilities in the original CSR order. Both kernels avoid materializing sampled logits. Single-launch dispatch is opt-in.

RTX 3080, BF16 query and key, feature width 64, FP32 probabilities. Values are pooled medians in µs from 36 samples per method and clock across three processes. Warm timings exclude plan preparation and compilation. Each cell gives CUDA Graph event time / synchronized eager wall time.

| Mask | Edge SDDMM + softmax | Multi-launch buckets | Single-launch buckets |
| --- | ---: | ---: | ---: |
| Synthetic | 14.68 / 113.84 | 17.24 / 120.56 | 14.68 / 66.61 |
| cage12 | 364.80 / 362.82 | 353.11 / 355.09 | 353.32 / 348.86 |
| p2p-Gnutella31 | 77.74 / 127.95 | 57.09 / 207.07 | 45.10 / 76.77 |

On Gnutella, single-launch dispatch cut Graph latency by 21.0% and eager latency by 62.9% against multi-launch buckets. Compared with separate edge SDDMM and softmax it cut Graph latency by 42.0% and eager latency by 40.0%. Graph timing on cage12 stayed within 0.1% of the multi-launch result. The original fused row kernel still led on synthetic at 14.59 µs Graph and 64.57 µs eager.

Gnutella incremental peak PyTorch tensor allocation was 591,872 bytes for the single-launch path and 1,183,744 bytes for the separate edge path. The bucket plan occupied an additional 65,548 bytes, shared by both bucketed variants and excluded from those incremental peaks. Across all measured modes and inputs the largest absolute error against the FP64 reference with FP32-rounded logits was 1.79e-7. Edge checks cover FP16, BF16 and FP32 Graph replay after changing the inputs, empty rows, odd feature width, and a separate BF16 case at the 1,024-edge fused limit.

Nsight Systems captured 32 calls per Gnutella path. The edge pipeline, multi-launch buckets and single-launch buckets used 2, 6 and 1 kernels per call, respectively. Median sums of kernel durations were 82.61, 58.23 and 45.83 µs. These sums exclude host time and inter-kernel gaps. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --bucket-sweep --phase "$phase" --out "results/local/sddmm-softmax-dispatch/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --bucket-sweep --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" --out "results/local/sddmm-softmax-dispatch/$matrix-$phase"
  done
done
```
