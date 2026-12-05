# Exact residual column compression on RTX 3080

[한국어](README.ko.md) · [Packed residual baseline](../packed/README.md)

We separate moderately sparse weights into a 2:4 matrix and its exact CSR remainder. Every benchmark arm uses the same cuSPARSELt 2:4 product, FP16 inputs, residual K tile of 16, FP32 residual accumulation and FP16 output. The research question is whether narrower residual column metadata can reduce residency and preserve warmed execution speed. Layered sparse weight formats motivated the comparison. [Lu et al., DAC 2026](https://arxiv.org/html/2607.08786)

The baseline packs one unsigned 16-bit column and one binary16 value into a 32-bit word. The chunk codec groups up to 16 consecutive entries within each CSR row and stores relative column offsets in one byte when they fit. Wide chunks carry the missing high bytes. The branchless variant makes the wide-byte load conditional through a mask. The row codec chooses its representation once per row. A row with a wide chunk uses packed words for all its entries. Other rows use a two-byte base per chunk, one-byte offsets and separate binary16 values. All layouts preserve entry order and weight bits. The experiment adds benchmark code. The library's default residual path still uses its established representation.

## RTX 3080 results

Graph timing includes the structured product and its residual kernel. Each condition uses the same input seed and interleaved methods. Setup has five timed repeats after one warm preparation and reports device-to-host transfer, CPU encoding and upload separately. GPU storage counts logical resident tensor bytes, including offsets and metadata. The benchmark compares decoded CPU data and full FP16 GPU output bits, both before capture and after changing the RHS. Sixteen output rows also pass a sampled FP64 comparison rounded to FP16.

Seven matrix/density settings with three seeds and four RHS widths produced 84 paired conditions. Every compressed format produced identical FP16 bits to packed, before and after input mutation. Each storage column gives the median fractional reduction in residual bytes. The last two columns give Graph latency increases relative to packed. Negative storage reductions indicate that the layout grows.

| Weight shape | Original sparsity | Chunk storage reduction | Row storage reduction | Branchless chunk latency increase | Row latency increase |
|---|---:|---:|---:|---:|---:|
| 1024² | 50% | 16.58% | 17.28% | 8.21% | 4.96% |
| 3072 × 8192 | 50% | 18.07% | 8.52% | 20.89% | 29.16% |
| 4096² | 40% | 18.48% | 21.48% | 32.34% | 16.65% |
| 4096² | 50% | 17.86% | 13.48% | 24.22% | 21.85% |
| 4096² | 55% | 13.26% | −0.39% | 21.07% | 28.78% |
| 4096² | 60% | 2.08% | −0.95% | 18.33% | 23.73% |
| 4096² | 70% | −7.19% | −2.10% | 11.27% | 11.42% |

None of the compressed layouts beat packed in the measured Graph pairs. At 4096² with 50% sparsity, chunk storage fell from 6.309 to 5.182 MB and combined structured-plus-residual storage fell by 4.48%. The corresponding medians for width 8 were 66.30 µs for packed, 83.12 µs for branchless chunks and 82.20 µs for row compression. Packed preparation took about 0.20 ms. Summing the phase medians gives about 7.12 ms for chunk preparation and 9.13 ms for row preparation. Preparation and slower replays rule out a speed break-even in these runs.

[1024²](canonical-1024-1024-0.5.csv) · [3072 × 8192](canonical-3072-8192-0.5.csv) · [4096² at 40% sparsity](canonical-4096-4096-0.6.csv) · [50%](canonical-4096-4096-0.5.csv) · [55%](canonical-4096-4096-0.45.csv) · [60%](canonical-4096-4096-0.4.csv) · [70%](canonical-4096-4096-0.3.csv)

Nsight Systems at 4096², RHS width 8 and 50% sparsity recorded 32 calls per method. Residual kernel medians were **28.930 µs** packed, **72.641 µs** branched chunks, **47.314 µs** branchless chunks and **45.123 µs** row compression. The shared cuSPARSELt kernel stayed between 46.24 and 46.40 µs. At 40% sparsity the row decoder took 60.228 µs versus 42.182 µs for packed.

[CPU codec check](codec-check.txt) · [CPU row codec check](row-codec-check.txt) · [Nsight kernel summaries](profile/)

## Reproduce

Run from the source checkout with PyTorch, Triton and cuSPARSELt.

```bash
prefix=torch_gpu_optimization.sparse.weights.benchmarks
CUDA_VISIBLE_DEVICES='' python -m "$prefix.sparse_weight_residual_column_codec" --benchmark
CUDA_VISIBLE_DEVICES='' python -m "$prefix.sparse_weight_residual_row_codec"
module="$prefix.sparse_weight_residual_delta_bench"
for config in '1024 1024 0.5' '4096 4096 0.6' '4096 4096 0.5' '4096 4096 0.45' \
  '4096 4096 0.4' '4096 4096 0.3' '3072 8192 0.5'; do
  read -r rows k density <<< "$config"
  python -m "$module" --rows "$rows" --k "$k" --density "$density" --widths 4 8 16 32 \
    --compare-rows --seeds 47 53 79 --out "canonical-$rows-$k-$density.csv"
done
```

For Nsight Systems, use one fixture and one method. For example, `--rows 4096 --k 4096 --density 0.5 --widths 8 --seeds 53 --compare-rows --profile row-delta` with CUDA profiler API capture and CUDA Graph node tracing.
