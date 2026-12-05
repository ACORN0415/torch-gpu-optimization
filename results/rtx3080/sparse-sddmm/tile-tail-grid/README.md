# One-grid hybrid SDDMM on RTX 3080

[한국어](README.ko.md)

`fuse_tile_tail=True` puts Tensor Core tile CTAs, flat SIMT CTAs and segmented SIMT CTAs in disjoint regions of one grid. The SIMT launchers use local program IDs for compact row bases and CSR output destinations. The option applies to mixed plans when each active queue uses the Tensor Core path's four warps. Plans with a single execution path and mixed plans requesting a different active warp count use the existing launches.

This uses the existing tile and tail computations. The default path keeps separate launch geometry. The candidate also works with the [fixed-buffer binder](../fixed-launch/), which prepares the fused launch without submitting it. Higher feature widths can increase register use. Independent offline SM86 compilation reached 255 registers per thread on some 769- and 1024-feature variants with 32 edges per CTA.

## Reproduce

Run from the repository root with the [source environment](../../../../README.md#repository-layout).

```bash
python results/rtx3080/sparse-sddmm/tile-tail-grid/check.py
module=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_tile_tail_bench
for dtype in fp16 bf16; do
  python -m "$module" --matrix-dir results/local/spmm-matrices \
    --fixtures mixed:1024 mixed:4096 irregular:4096 bcsstk17.tar.gz email-Eu-core.txt.gz \
    --widths 64 79 128 --dtype "$dtype" --out "tile-tail-grid-$dtype.csv"
done
```

## RTX 3080 results

The two methods used the same FP16/BF16 inputs, FP32 output, four-warps geometry, tile plan and fused SIMT queue settings. Three synthetic masks and two public matrices were tested at feature widths 64, 79 and 128 with three seeds. There were 90 trials. All outputs matched FP64 and the separate path, and changed-input CUDA Graph replay passed. The dedicated bound launch check passed 24 FP64 comparisons on a side stream. The existing heterogeneous queue test also passed all 96 cases. [Validation](correctness.txt)

Among 72 eligible mixed trials, the median paired reduction was **14.37% in CUDA Graph GPU time** and **23.71% in synchronized eager time**. The combined launch won 71 of 72 comparisons on each clock. The pure SIMT fallback had a median paired Graph change of 0.00%. [Paired comparisons](paired.csv) · [FP16 raw data](fp16.csv) · [BF16 raw data](bf16.csv)

| BF16 mask | Feature width | Separate Graph (µs) | One-grid Graph (µs) | Paired improvement |
| --- | ---: | ---: | ---: | ---: |
| Synthetic mixed 1024×1024 | 64 | 5.25 | 4.28 | 18.8% |
| bcsstk17 | 128 | 47.07 | 43.87 | 6.3% |
| email-Eu-core | 64 | 6.24 | 4.67 | 25.1% |

The first two timing columns are medians of seed medians. Improvements use the median of the same-seed ratios. Nsight Systems captured 32 calls per path. On bcsstk17 the two kernel medians were 25.15 and 17.26 µs, while the one-grid median was 39.30 µs. On email-Eu-core the two medians were 2.40 and 4.77 µs, and the one-grid median was 5.41 µs. [Nsight summaries](profile/) · [Source and input hashes](environment.json)

## Wider feature dimensions

On the synthetic mixed 1,024 × 1,024 mask, the separate and one-grid paths produced bit-identical FP32 outputs in 24 trials, including CUDA Graph replay after negating the input. We tested feature widths 257, 513, 769 and 1,024 with FP16 and BF16 inputs and three seeds. For widths above 512, the independent FP64 check scales absolute error by FP32 epsilon times the sum of absolute products so that highly cancelling dots use the scale of their operands. The largest observed absolute error was 0.000335 and the largest scaled error was 4.475, below the benchmark threshold of 8.

| Feature width | FP16 Graph reduction | BF16 Graph reduction |
| ---: | ---: | ---: |
| 257 | 21.54% | 21.78% |
| 513 | 37.75% | 37.73% |
| 769 | 34.03% | 33.92% |
| 1,024 | 15.85% | 16.24% |

Each reduction is the median of the three paired seed ratios. One-grid won 24 of 24 Graph comparisons and 23 of 24 synchronized eager comparisons. At feature width 1,024, the FP16 Nsight Systems capture recorded two separate kernel medians of 6.21 and 14.48 µs and a fused kernel median of 17.86 µs. [Paired results](wide-paired.csv) · [FP16](wide-fp16.csv) · [BF16](wide-bf16.csv) · [Nsight summaries](profile/)

Repeat the command above with `--fixtures mixed:1024 --widths 257 513 769 1024`. To reproduce the Nsight captures, use `--fixtures mixed:1024 --widths 1024 --dtype fp16 --seeds 1 --profile separate` or `--profile one-grid` in place of the CSV arguments.
