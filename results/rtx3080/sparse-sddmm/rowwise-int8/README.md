# Rowwise INT8 sampled dots on RTX 3080

[한국어](README.ko.md)

The experiment computes every output of a static CSR SDDMM in its original CSR order. It uses the same panel-local tile plan, destination format, SIMT flat queue, row segments and FP32 output for three routes:

- **Floating point** uses FP16 or BF16 inputs. The existing fused launcher is measured alongside a matched experimental kernel that sweeps the same feature tile sizes as INT8.
- **Prepared INT8** replaces both feature matrices with signed INT8 codes and one FP32 scale per row. Tensor Core tiles accumulate integer products in INT32 and apply both row scales at the store. The SIMT tail sums integer products represented exactly in FP32 and applies the same scales.
- **Dynamic INT8** uses the same dot kernel and includes two rowwise quantization launches for every invocation. The original inputs and preallocated INT8 workspace are both counted.

Magicube established that low-precision Tensor Core SpMM and SDDMM can speed up sparse operations on A100. This experiment uses rowwise scaling and the repository's existing CSR tile plan on Ampere. [Magicube, SC 2022](https://arxiv.org/abs/2209.06979)

## Primary comparison

Each cell is the median of four conditions (two seeds and FP16/BF16 inputs). Each condition uses the fastest measured floating-point route, prepared INT8 tile, and dynamic INT8 tile from feature blocks 32, 64 and 128. This is a comparison of measured configurations. It excludes the cost of selecting the tile size. [Primary samples](primary.csv)

| Matrix | Width | Floating point (µs) | Prepared INT8 (µs) | Dynamic INT8 (µs) |
|---|---:|---:|---:|---:|
| bcsstk17 | 128 | 31.73 | 26.31 | 53.32 |
| bcsstk17 | 512 | 95.95 | 63.66 | 112.42 |
| email-Eu-core | 512 | 14.45 | 10.74 | 16.30 |
| wiki-Vote | 512 | 66.90 | 43.64 | 82.51 |

Prepared INT8 was faster in 20 of the 48 individual conditions. Width 512 was its strongest setting across the three matrices, and every width-257 condition favored floating point. Dynamic INT8 took longer in all 48. At width 512, prepared feature storage fell 49.61% with FP32 scales included. On bcsstk17, the two input matrices occupy 22,474,752 bytes in FP16/BF16 or 11,325,168 bytes as INT8 plus scales. Dynamic uses the sum of these payloads.

## Holdout and numerical error

The holdout has 24 BF16 conditions with widths 17, 128, 257 and 512. At width 512, prepared INT8 reduced latency 29.3–29.6% on bcsstk17, 32.8–33.1% on ca-GrQc and 31.4–31.5% on cage12. The latter two sent every edge to SIMT at cutoff 96. Large-width gains therefore also occurred in the SIMT path with lower input storage. Prepared INT8 won 11 of the 24 holdout conditions. Dynamic INT8 won none. [Holdout samples](heldout.csv)

Relative RMS error against the original FP64 inputs was 0.67–1.06% for normal features and 0.12–0.83% for outlier features. The maximum sampled absolute error in the outlier family was 74.50. Large values can dominate the relative RMS denominator, so both metrics are reported. Against FP64 applied to *quantized* inputs and scales, the maximum observed error scaled by FP32 epsilon and the sum of product magnitudes was below 0.80. The matched comparison uses a limit of 8 for quantized arithmetic and 8 or 16 for floating point depending on width. The existing BF16 path reached 8.56 on the wide outlier case. This experiment measures sampled dot accuracy, with generated features and no downstream model evaluation.

## Nsight Systems

For bcsstk17 at width 512 (FP16, seed 13, cutoff 64), the fused kernel median was 96.46 µs in floating point, 64.37 µs with prepared INT8 and 64.58 µs after dynamic quantization. The dynamic trace contained 128 fused kernels and 256 quantizers with a pooled median of 24.71 µs per quantizer. The prepared trace had one long 667.02 µs invocation. Triton emitted SM86 signed INT8 `mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32` for mixed tile/segment cases. The fused kernel timing includes Tensor Core and SIMT work. [FP16](fp-64-kernel.csv) · [Prepared INT8](prepared-128-kernel.csv) · [Dynamic INT8](dynamic-128-kernel.csv)

## Reproduce

Use the Matrix Market and SNAP files with hashes listed in [environment.txt](environment.txt).

```bash
export PYTHONPATH="$PWD/src"
bench=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_bench
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --features 79 128 257 512 --seeds 13 83 --dtypes fp16 bf16 --minimum 64 --out primary.csv
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,ca-GrQc.txt.gz,cage12.tar.gz} \
  --features 17 128 257 512 --seeds 101 --dtypes bf16 --distributions normal outliers --minimum 96 --out heldout.csv
for method in fp-64 prepared-128 dynamic-128; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
    --cuda-graph-trace=node --sample=none -o "$method" python -m "$bench" \
    --matrices "$matrix_dir/bcsstk17.tar.gz" --features 512 --dtypes fp16 --seeds 13 --minimum 64 \
    --profile "$method"
  nsys stats --report cuda_gpu_kern_sum --format csv "$method.nsys-rep"
done
```

Nine shuffled rounds time 32 calls per CUDA Graph. Reference checks compare up to 8,192 CSR outputs per case to FP64 dot products of both original inputs and the exact INT8 codes times their row scales. All quantized tile choices agree on the full output. On graph replay, both inputs change magnitude, and the dynamic variants rebuild deliberately cleared code buffers and NaN scales. Real patterns use generated feature values, including a case with repeated outlier channels and zero rows. Storage figures are input payload and quantization workspace and exclude the shared CSR plan, output and allocator rounding.

[Aligned feature rows and fused input preparation](feature-pitch/README.md)
