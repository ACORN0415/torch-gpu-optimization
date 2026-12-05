# SIMT GEMV for single-row CUDA linear

The producer reads the original contiguous weight, performs an FP32 dot-product reduction along K and writes each output directly when unsplit. With multiple splits it writes FP32 partials and uses the existing deterministic reduction before casting. Each CTA processes a small number of adjacent weight rows. The matched comparisons use one input row, FP16 or BF16 inputs and same-dtype output. PyTorch reduced-precision FP16/BF16 reductions are disabled.

RTX 3080, medians in µs, FP16 / BF16. Each sweep cell pools 51 batches over three processes, and each holdout cell pools 18. Batch timing averages eight calls. The table lists the best pooled SIMT Graph configuration for each sweep dtype; the holdout uses one fixed configuration per K regime.

| Suite | N × K | PyTorch Graph | Best fixed Split-K Graph | SIMT GEMV Graph |
| --- | ---: | ---: | ---: | ---: |
| Sweep | 63 × 131,075 | 32.26 / 31.87 | 56.06 / 55.29 | 30.72 / 30.06 |
| Sweep | 64 × 131,072 | 32.74 / 35.33 | 32.50 / 36.74 | 29.70 / 32.62 |
| Sweep | 191 × 65,539 | 44.54 / 44.42 | 76.67 / 75.75 | 41.09 / 40.96 |
| Sweep | 512 × 8,192 | 16.38 / 18.69 | 19.20 / 20.61 | 15.99 / 18.82 |
| Sweep | 4,096 × 4,096 | 54.53 / 56.94 | 54.14 / 54.53 | 50.18 / 50.43 |
| Holdout | 67 × 131,077 | 33.98 / 35.52 | 58.62 / 57.98 | 32.06 / 31.04 |
| Holdout | 193 × 65,543 | 46.71 / 44.42 | 77.18 / 76.80 | 41.98 / 41.54 |
| Holdout | 513 × 8,209 | 19.90 / 19.39 | 26.24 / 26.37 | 25.28 / 26.10 |
| Holdout | 4,033 × 4,097 | 53.50 / 53.50 | 81.08 / 77.69 | 53.76 / 53.76 |

The long-K holdout used two outputs per CTA, K tile 512, four warps and 16 splits. It reduced Graph latency by 5.6–12.6% versus PyTorch across the two shapes and two dtypes. The same cases remained slower in synchronized eager because the two Triton launches and host work are included. The short-K holdout used four outputs per CTA, K tile 512 and one split. Its sweep win at 4,096 × 4,096 did not carry over to the nearby odd shapes. The 64 × 131,072 BF16 sweep showed substantial run-to-run variation across methods. The GEMV option does not change default linear dispatch.

At N=191 the selected SIMT layout uses 12,224 bytes of explicit FP32 partial storage, versus 48,896 for the selected 64-way Tensor Core Split-K. The single-launch SIMT settings request no explicit partial workspace. The CUDA Graph and allocator pools are outside these logical sizes.

Nsight Systems traced 32 eager FP16 calls at N=191, K=65,539. PyTorch, Tensor Core Split-K 64 and SIMT split 16 each launched two kernels. The median summed durations were 44.58, 74.83 and 40.02 µs. [Kernel summaries](profile/)

Maximum SIMT absolute errors versus the rounded FP64 reference were 0.0009765625 in FP16 and 0.0001220703125 in BF16. CUDA Graph checks changed the inputs after capture and covered odd tiles, empty splits, zero output/zero K and an explicit output buffer.

```bash
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_split_bench --phase "$phase" --out "results/local/simt-gemv-split/run-$phase"
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_split_bench --holdout --phase "$phase" --out "results/local/simt-gemv-split/holdout-$phase"
done
```

[Prepared calls with reusable scratch](prepared/)

[Weight row pitch and packed layout cost](weight-pitch/)

[Prepared single-launch GEMV crossover and loop pipelining](prepared-crossover/)

[Eight-way SIMT for narrow deep-K shapes](narrow-split-tuning/)

[Empty-split compaction and singleton launch elision](compact-empty-splits/)
