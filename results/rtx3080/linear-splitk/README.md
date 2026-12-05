# Deterministic split-K linear on RTX 3080

[한국어](README.ko.md)

The inference prototype multiplies contiguous FP16 or BF16 input by the transpose of a contiguous weight. One kernel computes FP32 partial sums for contiguous, disjoint K tiles. When there is more than one split, a second kernel reduces those sums in a fixed order and casts to the input dtype. The same GEMM tile configuration is used for the unsplit Triton control. PyTorch uses `torch.nn.functional.linear` with reduced-precision FP16 and BF16 reductions disabled. The experiment tests conventional Split-K. The aggregate-work strategy in [Stream-K](https://arxiv.org/abs/2301.03598) motivates measuring tile underfill.

CUDA Graph numbers use events. Eager numbers include synchronized wall time, launch overhead and allocation. Three independent processes contributed 18 samples per cell. The table shows pooled medians in µs. The best split column selects the lowest Graph median among splits 2, 4, 8 and 16 for that case. Eager uses the same selected split. Raw CSVs record every measured split.

| Dtype | M × N × K | Split | Graph PyTorch | Graph Triton unsplit | Graph split | Eager PyTorch | Eager split |
|---|---|---:|---:|---:|---:|---:|---:|
| bfloat16 | 1 × 65 × 4099 | 16 | 11.43 | 55.72 | 12.15 | 30.63 | 86.22 |
| bfloat16 | 1 × 512 × 4096 | 8 | 12.28 | 27.90 | 12.84 | 24.74 | 87.48 |
| bfloat16 | 4 × 1024 × 8192 | 8 | 31.62 | 74.49 | 31.87 | 45.31 | 88.18 |
| bfloat16 | 16 × 2048 × 4096 | 8 | 40.09 | 41.34 | 31.87 | 47.16 | 85.62 |
| bfloat16 | 16 × 4096 × 4096 | 4 | 56.75 | 62.93 | 56.83 | 62.57 | 91.61 |
| bfloat16 | 32 × 4096 × 4096 | 4 | 58.37 | 62.81 | 61.48 | 64.12 | 94.64 |
| float16 | 1 × 65 × 4099 | 16 | 11.43 | 55.68 | 13.99 | 33.89 | 86.42 |
| float16 | 1 × 512 × 4096 | 8 | 13.53 | 29.70 | 16.05 | 23.57 | 89.40 |
| float16 | 4 × 1024 × 8192 | 16 | 30.98 | 80.77 | 30.46 | 41.53 | 87.65 |
| float16 | 16 × 2048 × 4096 | 4 | 45.06 | 44.41 | 32.34 | 50.25 | 85.68 |
| float16 | 16 × 4096 × 4096 | 2 | 56.75 | 62.63 | 58.88 | 62.01 | 90.26 |
| float16 | 32 × 4096 × 4096 | 2 | 58.84 | 63.83 | 61.78 | 65.02 | 90.92 |

The strongest case was M=16, N=2048, K=4096. Graph latency fell 28% from PyTorch for FP16 and 21% for BF16. These splits request 512 KiB and 1 MiB of FP32 workspace respectively. No tested split improved eager latency versus PyTorch. The best cases are selected within the same sweep, so they do not establish a general selection rule. Workspace columns cover the prototype's explicit partial tensor and exclude allocator peaks, graph pool effects, and PyTorch internals.

Outputs were validated against FP64 matrix multiplication rounded to the requested output dtype. The worst Triton absolute errors over all shapes and split counts were 0.001953125 (FP16) and 0.015625 (BF16). The worst per-case RMS errors were approximately 0.000100 and 0.000479. Each candidate reproduced its own output exactly on immediate repetition. This is compatible with rounding differences between algorithms, as analyzed by [Taming Bitwise Behavior in GPU Kernels with Tensor Core](https://arxiv.org/abs/2609.11356). Separate checks covered replay after input changes, K smaller than the split count, zero K, zero M and output width 4,194,241.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_splitk_bench --phase "$phase" --out "results/local/linear-splitk-final/run-$phase"
done
```

[Nsight Systems summaries](profile/) cover 32 FP16 calls per method for M=16, N=2048, K=4096. PyTorch and the unsplit Triton control each launched one CUDA kernel per call with medians of 43.91 µs and 43.33 µs. The four-way split launched one partial kernel (28.40 µs median) and one reduction kernel (2.18 µs median) per call. The trace reports kernel durations and launch counts independently of Graph replay timing.

[Single-launch output and K tile sweep](single-tiles/)

[Output reuse and fixed-argument eager launch](output-reuse/)

[Prepared linear API with validated fixed buffers](prepared/)

[Prepared linear with fused bias](prepared-bias/)

[Prepared linear with fused GELU](prepared-gelu/)

[Prepared two-layer MLP with an in-place GELU control](prepared-mlp/)

[Prepared MLP with fused residual addition](prepared-mlp-residual/)

[Independent MLP projection tile sweep and holdout](prepared-mlp-tiles/)

[Splitting the final partial output wave](tail-wave/)

[Balanced aggregate K-block scheduling](balanced-stream-work/)

[SIMT single-row GEMV with deterministic splits](simt-gemv/)

[Grouped GEMM tile traversal](tile-raster/)

[Omit empty deterministic Split-K partitions](compact-empty-splits/)

[Native CUTLASS GEMM, Split-K and Stream-K comparison](cutlass/)
