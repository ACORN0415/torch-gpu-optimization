# Fixed-order IEEE linear near output and reduction boundaries

[한국어](README.ko.md) · [Comparator build and arithmetic](../README.md)

The RTX 3080 comparison uses FP32 activations, packed FP16 and BF16 weights, fixed 512-element K spans, and the same FP32 reducer for the Triton policy and the pinned CUTLASS SIMT producer. Both use equal explicit scratch for each input. Each paired condition uses the same shape, dtype, input seed, and clock with shuffled method order. The benchmark checks sampled columns against FP64 and compares every final output bit before and after CUDA Graph replay with changed input. The exposed CUTLASS partials also match the fixed Triton comparator bit for bit. The prepared Triton policy only exposes the final output.

A pair is in the two-tail group when N and K both have a remainder modulo 32. The 14 discovery shapes and 16 additional shapes use different seeds. Percentages are the medians of the paired CUTLASS latency reductions relative to the Triton policy. Positive values favor CUTLASS.

| Sweep | Clock | Shape group | CUTLASS wins | Median reduction |
|---|---|---|---:|---:|
| Discovery | CUDA Graph | Two tails | 60/60 | 15.41% |
| Additional shapes | CUDA Graph | Two tails | 72/72 | 12.61% |
| Discovery | CUDA Graph | Other | 18/24 | 3.50% |
| Additional shapes | CUDA Graph | Other | 21/24 | 3.29% |
| Discovery | Eager wall | Two tails | 56/60 | 13.06% |
| Additional shapes | Eager wall | Two tails | 13/72 | −13.30% |

All 180 input conditions passed the output and replay checks. For batch 12 and K=3073, CUTLASS won all six Graph pairs at N=4097 and Triton won all six at N=4096. The eager measurements include the Python and ctypes dispatch paths. Their reversal between sweeps limits the evidence to Graph execution when choosing a backend based on these results. The two-tail pattern is a candidate within these tested shapes on SM86. Shape, physical row pitch, and the number of split or output tiles vary together in these timings.

## Nsight Systems

M=12, BF16 weights, seed 1, and 32 timed Graph calls per method. Values are median kernel duration in microseconds. Both methods use the same reducer, which is timed separately from the producer.

| N × K | CUTLASS producer | Triton producer | CUTLASS reducer | Triton reducer |
|---|---:|---:|---:|---:|
| 6145 × 3073 | 71.683 | 85.540 | 2.752 | 3.632 |
| 6144 × 3073 | 71.236 | 72.259 | 2.784 | 2.944 |
| 6145 × 3072 | 72.045 | 75.091 | 2.560 | 2.592 |

[Discovery timings](odd-shape-policy.csv) · [Additional timings](odd-shape-holdout.csv) · [Kernel summaries](profile/)

## Reproduce

From the repository root, follow the [baseline build instructions](../README.md#reproduce). Set `library` to the resulting shared-object path.

```bash
module=torch_gpu_optimization.linear.benchmarks.linear_ieee_cutlass_bench
python -m "$module" --library "$library" --methods triton-policy --dtypes fp16 bf16 \
  --shapes 9x4097x3073 12x4097x3073 16x4097x3073 12x4096x3073 12x4097x3072 \
  9x6145x3073 12x6145x3073 16x6145x3073 12x6144x3073 12x6145x3072 \
  12x8193x3073 16x8193x3073 8x6145x3073 17x6145x3073 \
  --order-seed 133 --out odd-shape-policy.csv
python -m "$module" --library "$library" --methods triton-policy --dtypes fp16 bf16 \
  --shapes 10x4098x3075 14x4127x3073 15x4097x3077 10x5121x2817 14x6146x3075 \
  15x6175x3169 10x8194x4097 14x8319x3585 15x6017x3009 10x6145x2049 14x4097x4097 \
  15x4097x1537 10x6144x3075 14x6146x3072 15x6144x3072 14x6176x3075 \
  --seeds 5 7 11 --order-seed 293 --out odd-shape-holdout.csv
for shape in 12x6145x3073 12x6144x3073 12x6145x3072; do
  for method in cutlass-simt triton-policy; do
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
      --cuda-graph-trace=node --sample=none -o "odd-$shape-$method" \
      python -m "$module" --library "$library" --shapes "$shape" --dtypes bf16 --seeds 1 --profile "$method"
    nsys stats --report cuda_gpu_kern_sum --format csv "odd-$shape-$method.nsys-rep"
  done
done
```
