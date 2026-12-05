# Prepared batched residual RMSNorm on RTX 3080

`prepare_residual_rms_norm(update, residual, weight, scale=..., combined=..., out=...)` binds contiguous 2D FP16 or BF16 CUDA input and separate output buffers. One program per row applies scaling, then residual addition, then RMSNorm. Both the rounded residual sum and the normalized output are returned. As in Granite, the scaled update, the residual sum and the normalized values before multiplication by the weight are rounded to the input dtype. RMSNorm reduction and scaling use FP32. The implementation shares the kernel with the existing single-row Granite decode path.

The comparator uses the same two outputs and operands. PyTorch eager materializes each stage. PyTorch out reuses both outputs and staging buffers. Static full-graph torch.compile uses `emulate_precision_casts=True` to preserve eager low-precision boundaries. In development the default compiler configuration changed some summed residual values around cancellation, so it was unsuitable for this rounding contract.

Three processes contributed 24 samples per cell. Values are pooled medians in µs. Graph uses CUDA events, and eager uses synchronized wall time. Preparation and compilation are excluded.

| Dtype | Rows × Width | Clock | PyTorch eager | PyTorch compiled | PyTorch out | Prepared Triton |
|---|---:|---|---:|---:|---:|---:|
| bfloat16 | 1 × 2048 | eager-wall | 170.93 | 93.86 | 156.02 | 30.48 |
| bfloat16 | 1 × 2048 | graph-gpu | 18.09 | 10.83 | 18.05 | 10.15 |
| bfloat16 | 3 × 73 | eager-wall | 176.40 | 95.36 | 140.05 | 31.88 |
| bfloat16 | 3 × 73 | graph-gpu | 17.96 | 10.20 | 18.52 | 10.20 |
| bfloat16 | 16 × 4096 | eager-wall | 166.50 | 99.12 | 129.51 | 31.08 |
| bfloat16 | 16 × 4096 | graph-gpu | 25.05 | 14.30 | 24.06 | 12.63 |
| bfloat16 | 128 × 4096 | eager-wall | 166.59 | 94.22 | 123.33 | 32.74 |
| bfloat16 | 128 × 4096 | graph-gpu | 40.32 | 16.94 | 42.32 | 13.87 |
| bfloat16 | 512 × 2048 | eager-wall | 198.38 | 111.29 | 139.63 | 37.45 |
| bfloat16 | 512 × 2048 | graph-gpu | 66.65 | 17.45 | 66.52 | 16.51 |
| float16 | 1 × 2048 | eager-wall | 169.46 | 94.93 | 114.20 | 29.94 |
| float16 | 1 × 2048 | graph-gpu | 19.79 | 10.03 | 18.89 | 10.41 |
| float16 | 3 × 73 | eager-wall | 177.43 | 95.33 | 148.07 | 30.50 |
| float16 | 3 × 73 | graph-gpu | 18.22 | 11.52 | 19.03 | 12.46 |
| float16 | 16 × 4096 | eager-wall | 166.98 | 96.58 | 139.65 | 30.31 |
| float16 | 16 × 4096 | graph-gpu | 26.07 | 10.36 | 26.28 | 10.58 |
| float16 | 128 × 4096 | eager-wall | 166.23 | 96.11 | 123.51 | 32.26 |
| float16 | 128 × 4096 | graph-gpu | 37.03 | 11.90 | 38.10 | 11.69 |
| float16 | 512 × 2048 | eager-wall | 179.12 | 99.68 | 153.51 | 33.55 |
| float16 | 512 × 2048 | graph-gpu | 66.82 | 17.88 | 67.29 | 18.60 |

The prepared path needs only the two output tensors. The explicit PyTorch out comparator also reserves a low-precision staging tensor, two FP32 matrices and one FP32 scalar per row. These are explicit buffer requirements and do not measure allocator peaks or compiler-internal storage.

All rounded residual outputs matched PyTorch eager bit for bit. The normalized outputs passed the recorded tolerance checks. Additional checks cover odd widths, empty batches, aliased outputs, FP32 scalar underflow and overflow, and CUDA Graph replay after updating input, residual and weight and poisoning both outputs.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.normalization.benchmarks.residual_rms_norm_bench --phase "$phase" --out "results/local/residual-rms-norm-final/run-$phase"
done
```

At 16 × 4096, the prepared path cut synchronized eager time by about 69% against compiled PyTorch in this harness. Graph medians were comparable at FP16, with 10.36 µs compiled and 10.58 µs prepared. On BF16 at the same shape they were 14.30 and 12.63 µs. Across all tested shapes, the Graph advantage varied.

[Nsight Systems](profile/) captured 32 FP16 calls at 16 × 4096. The prepared and compiled methods each launched one kernel per call, with medians of 2.24 and 2.27 µs. The explicit torch out path launched ten kernels. The representative prepared path uses no extra staging tensors. The explicit PyTorch out path reserves about 640 KiB of staging in this shape, in addition to both outputs.

The [legacy norm check](granite-check.log) passed, and a [direct comparison with the prior implementation](granite-legacy-direct.log) matched both Granite expert outputs bit for bit, including deliberately cancellation-heavy inputs. The [expert check](granite-expert-check.log) separately shows existing cancellation differences versus summing experts in PyTorch first.

[Grouping short rows per CUDA program](row-groups/)

[Warp and row grouping sweep](warp-sweep/)

[Normalized-only output and allocation savings](normalized-only/)
