# Independent Tensor Core and CSR warp counts

An optional two-launch schedule lets the Tensor Core and SIMT residual paths use different warp counts. Both kernels write the same output tensor to disjoint row sets. The split uses the existing compact index plan and no intermediate output. Empty launch groups are skipped. Each separate specialization also removes the combined kernel's runtime dispatch branch.

RTX 3080, FP16 values and dense features, FP32 accumulation and output. Warm CUDA Graph and synchronized eager timing pools 90 batches per method and clock, with 12 calls per batch across three processes. Preparation, upload and compilation are excluded.

Graph medians in µs. The first and third timing columns select the fastest option in their family per case.

| Mask and width | Best single compact | Single compact, 2 warps | Best split (TC / CSR warps) | Split 2 / 2 |
| --- | ---: | ---: | ---: | ---: |
| bcsstk17, 64 | 21.20 | 21.20 | 22.61 (4 / 2) | 23.98 |
| bcsstk17, 128 | 30.29 | 30.89 | 30.72 (4 / 2) | 31.79 |
| ca-GrQc, 64 | 56.75 | 56.75 | 35.67 (4 / 1) | 45.74 |

The best ca-GrQc split reduced Graph latency by 37.1% against the best single compact kernel. The FP32 CSR control still led at 29.78 µs. The fastest split eager medians were 97.54, 95.68 and 99.95 µs in table order, compared with compact single-kernel medians of 67.14, 69.04 and 72.05 µs. The split is an opt-in schedule.

Nsight Systems captured 32 replays per ca-GrQc path. With the same warp count, the single-kernel median was 58.52 µs, while the split had two kernels totaling 44.96 µs median. The 4 / 1 split had a median sum of 35.97 µs, with the 25,908-CTA residual kernel taking 32.80 µs median. [Kernel summaries](profile/)

Maximum absolute error against PyTorch CSR was 1.34e-5. FP16 and BF16 split Graph replay passed at width 67 after changing both inputs.

```sh
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 64' 'bcsstk17.tar.gz 128' 'ca-GrQc.txt.gz 64'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --split-sweep --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-warp-split/$matrix-v$width-$phase"
  done
done
```
