# Packed QKV alignment and BF16 projection precision on RTX 3080

[한국어](README.ko.md)

The benchmark compares exact-width packing, row-only padding to eight elements, and padding each block and row to eight, sixteen or thirty-two. The Q/K/V weights, shared input, attention mask and output contract are identical within each case. The five layouts write different projection pitches and can select different cuBLAS kernels. Comparisons between layouts can change both feature start offsets and the output width of the GEMM.

One graph measures the projected attention pipeline and a separate graph measures the packed projection. Medians come from eleven shuffled rounds per graph family. Each sample is timed with two replays of a 32-call Graph. Use the Nsight kernel measurements for attribution to a specific kernel. Row padding contributes to both the packed weight and projection output sizes, which are recorded separately.

The benchmark fixes reduced-precision BF16 reduction to off across all layouts. For correctness it projects the BF16 input and weights in FP64, rounds the features to BF16 and evaluates sampled attention in FP64. Each selected runtime output is also checked against FP64 attention using the actual projected tensors. Sampled rows include the eight highest-degree rows. Replay changes the shared input and poisons the packed and output buffers.

On the 512-row synthetic fixture with QK width 79, V width 19, reduction 192 and seed 57, the fully unaligned layout differed from the independent projected reference by up to 0.015625 in its attention output with reduced precision enabled. Disabling reduced precision lowered the maximum difference to 0.0000111. The reported diagnostic computes attention in FP64 from both sets of BF16 projected features, isolating the projection's contribution. This diagnostic uses the option shown below to allow reduced precision and raises when the projection-induced difference exceeds the comparison tolerance.

```sh
export PYTHONPATH="$PWD/src"
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_qkv_layout_bench \
  --matrices results/local/spmm-matrices/{email-Eu-core.txt.gz,ca-GrQc.txt.gz,wiki-Vote.txt.gz} \
  --out /tmp/qkv-layout.csv
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_qkv_layout_bench \
  --sizes 512 --widths 79 --value-widths 19 --seeds 57 --allow-reduced-precision \
  --out /tmp/qkv-layout-reduced-precision.csv
```

The main run tested 40 combinations from synthetic 512- and 2,048-row inputs and three public masks. Each fixture used QK widths 33 and 79, value widths 19 and 65, and seeds 57 and 83. The table gives median paired changes relative to 16-element block and row alignment. Positive latency changes are slower.

| Block / row alignment | Pipeline latency | Projection-only latency | Packed weight and output bytes | Faster pipeline pairs |
|---|---:|---:|---:|---:|
| 1 / 1 | +70.0% | +40.8% | −16.7% | 0 / 40 |
| 1 / 8 | +52.1% | +1.8% | −14.7% | 4 / 40 |
| 8 / 8 | +2.9% | +1.8% | −8.9% | 10 / 40 |
| 32 / 32 | +2.2% | +4.1% | +22.5% | 12 / 40 |

At widths 33 and 19, eight-element alignment saved 18.75% of the packed buffers. Synthetic fixtures and email-Eu-core improved, while ca-GrQc regressed by 10.8% and wiki-Vote by 26.8% on the median of their two seeds. The default remains 16. With reduced precision off, the maximum initial output difference from the independent projected reference was 0.00419 across all five layouts. The maximum after replay was 0.00150. These are sampled maximum errors and include the effect of BF16 feature rounding before attention.

[Matched results](final.csv) · [BF16 diagnostic](precision.log) · [Environment](environment.txt)

Three separate repeat processes on the synthetic fixtures contributed 24 more paired cases. The 8-element layout saved 8.9% in median packed bytes and increased median pipeline latency by 1.7%. The fully unaligned layout was slower in all 24 repeats. The reduced-precision reproduction failed the predeclared tolerance on four sampled elements. The largest absolute difference among those failing elements was 0.01260. [Repeat 1](final-repeat-1.csv) · [Repeat 2](final-repeat-2.csv) · [Repeat 3](final-repeat-3.csv) · [Tolerance failure](reduced-check.log)

On the 512-row synthetic case at widths 79 and 19, Nsight Systems recorded 128 calls per layout with reduced precision off. Exact-width packing selected a different GEMM and used a separate Split-K reduction. Padding only the end kept the same GEMM family as the 16-element layout, but its attention kernel took 6.63 µs versus 4.80 µs. These are kernel medians measured independently.

| Block / row alignment | GEMM (µs) | Split-K sum (µs) | Attention (µs) |
|---|---:|---:|---:|
| 1 / 1 | 7.33 | 2.88 | 7.20 |
| 1 / 8 | 5.31 | — | 6.63 |
| 8 / 8 | 4.99 | — | 4.74 |
| 16 / 16 | 5.06 | — | 4.80 |
| 32 / 32 | 4.93 | — | 4.64 |

[Exact-width profile](layout-1-1-kernel.csv) · [Row-only profile](layout-1-8-kernel.csv) · [8-element profile](layout-8-8-kernel.csv) · [16-element profile](layout-16-16-kernel.csv) · [32-element profile](layout-32-32-kernel.csv)
