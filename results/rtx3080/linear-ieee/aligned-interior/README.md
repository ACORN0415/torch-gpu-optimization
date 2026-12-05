# Aligned packed weights and interior tiles for SM86 IEEE Linear

[한국어](README.ko.md)

Use `pack_linear_ieee_weight(weight, align_columns=True)` to pack low-precision weights once with a row pitch rounded up to 128 elements. The logical `(N, K)` shape stays the same. On SM86 with FP16 or BF16 packed weights, the prepared kernel can skip per-element column and K masks on complete tiles. The optimized path uses batch 9–16, N at least 4,096 with a partial 128-column tile, K at least 2,048, 512-element K splits, and an aligned packed pointer and row pitch. Bounds checks still cover the last output tile, the last K tile, and all activation rows. The producer keeps the same FP32 FMA chain and the reducer consumes the same partitions in ascending order.

```python
from torch_gpu_optimization.linear.linear_ieee import pack_linear_ieee_weight, prepare_linear_ieee

packed = pack_linear_ieee_weight(weight, align_columns=True)
run = prepare_linear_ieee(activation, packed)
output = run()
```

The pack is outside the timed execution. Replacing ordinary packed weights adds `K * (ceil(N/128)*128 - N) * element_size` bytes to the resident weight. The split workspace is unchanged. Retaining both buffers adds the size of the full pitched buffer.

## RTX 3080 results

Nine shapes used two normal and two uniform input seeds with both FP16 and BF16, for 72 matched conditions. All checked outputs and replays were bit-identical to the fixed Triton reference. The benchmark also checked sampled outputs against FP64 and compared every exposed partial bit. Both prepared Triton policies expose only the final output.

The five shapes that actually enter the interior-tile path account for 40 conditions. Other shapes are controls outside the dispatch criteria. Each percentage below is the median reduction in CUDA Graph time across the 40 paired conditions. The pitched masked control uses the same packing, tile, and warp count as the new path on all eligible shapes.

| Comparison with the pitched Triton policy | Pitched policy faster | Paired Graph latency reduction |
|---|---:|---:|
| Ordinary packed Triton policy | 36/40 | 17.51% |
| Pitched Triton with masks | 39/40 | 10.18% |
| Ordinary packed CUTLASS SIMT | 20/40 | 0.07% |
| Pitched CUTLASS SIMT | 19/40 | −0.46% |

For `12×6145×3073`, median Graph times were **88.28 µs** for ordinary packed Triton, **82.92 µs** for the pitched masked control, **73.55 µs** for pitched Triton with interior tiles, and **72.98 µs** for pitched CUTLASS. Pitching that weight adds 780,542 bytes, or 2.07%, to one resident packed copy. For `15×7425×3089`, pitched Triton was **82.33 µs** and pitched CUTLASS **90.90 µs**. For `9×4097×3073`, pitched Triton was **54.55 µs** and pitched CUTLASS **49.21 µs**. Eager wall timings varied across seeds. Graph execution supports the opt-in path for these shapes.

Nsight Systems measured the BF16 `12×6145×3073` producer at **85.530 µs** for ordinary packed Triton, **81.994 µs** for pitched masked Triton, **70.916 µs** for pitched Triton with interior tiles, and **71.530 µs** for pitched CUTLASS. Each median uses 32 Graph launches. The three pitched controls each spent about 2.75–2.77 µs in the shared reducer.

[Normal input CSV](production-interior-normal.csv) · [Uniform input CSV](production-interior-uniform.csv) · [GPU correctness](correctness.txt) · [Nsight kernel summaries](profile/)

## Reproduce

From the repository root with the [source environment](../../../../README.md#repository-layout), build the [pinned CUTLASS comparator](../cutlass-simt/README.md#reproduce). Set `library` to its shared-object path.

```bash
module=torch_gpu_optimization.linear.benchmarks.linear_ieee_cutlass_bench
python -m torch_gpu_optimization.linear.checks.linear_ieee_check
for distribution in normal uniform; do
  if [[ $distribution == normal ]]; then seeds=(19 47); order=321; else seeds=(23 53); order=617; fi
  python -m "$module" --library "$library" --dtypes fp16 bf16 \
    --methods triton-policy cutlass-pitched triton-pitched-masked triton-pitched-policy \
    --distribution "$distribution" --seeds "${seeds[@]}" --order-seed "$order" --calls 32 \
    --shapes 9x4097x3073 12x6145x3073 14x6146x3075 15x7425x3089 16x7423x3057 \
    12x6144x3073 8x5121x2049 17x4171x2945 24x4096x4096 --out "production-interior-$distribution.csv"
done
```

To reproduce the kernel breakdown, run each method with `--shapes 12x6145x3073 --dtypes bf16 --seeds 19 --profile METHOD` under Nsight Systems with `--capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --cuda-graph-trace=node --sample=none`.
