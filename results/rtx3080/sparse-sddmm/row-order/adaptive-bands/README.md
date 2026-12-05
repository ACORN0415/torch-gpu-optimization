# Adaptive 64-row bands for hybrid SDDMM

[한국어](README.ko.md)

The opt-in CPU planner compares three row orders inside each 64-row band. It tries the incoming order and greedy Jaccard clustering with exact column IDs or groups of eight columns. Each row can move only inside its band. Scoring counts 256 lanes for each eligible 16×16 Tensor Core tile and four units for each SIMT edge under the actual panel-column packing rule. A tie keeps the earliest candidate, starting with the incoming order. Local clustering is motivated by the use of adaptive similarity and denser fragments in BlockSmith. [BlockSmith paper](https://doi.org/10.1145/3828547)

Apply the returned CPU permutation with `make_hybrid_plan(..., row_order=order, panel_columns=True)` and use the same tile minimum in both steps. Both paths preserve the original CSR positions and FP32 output. Changed Tensor Core and SIMT assignments can alter rounding. The similarity matrix is at most 64×64, and sorting and workspace still scale with the number of stored entries in each band.

Each trial used the same inputs and preallocated FP32 outputs. Independent FP64 comparisons covered the original input and CUDA Graph replay after changing its sign and filling outputs with NaNs. The focused six-case GPU check covered pitched features, output guards, split and unified launches, FP16/BF16 and multiple feature widths. The independent reviewer also checked the cost proxy against 480 CPU plans.

## RTX 3080 results

The two main launch policies covered 192 conditions across four matrices, widths 32, 79, 128 and 257, FP16/BF16 and three seeds. The one-grid repeat added 60 conditions across five matrices at widths 79 and 128. The maximum absolute error against the FP64 oracle was 0.000086. The warmed prebound calls reported zero temporary PyTorch allocation in every condition.

| Matrix | Adaptive RCM Graph reduction vs RCM | Estimated Graph calls to recover setup | Plan memory vs RCM |
| --- | ---: | ---: | ---: |
| bcsstk17 | 8.27–11.55% | 51,000–122,000 | −4.19% |
| email-Eu-core | 9.62–11.41% | 20,000–24,000 | +3.07% |
| wiki-Vote | 3.37–4.07% | 194,000–266,000 | −0.22% |
| ca-GrQc | 1.03–1.98% | 625,000–1,250,000 | −0.25% |
| cage12 | 1.83% | 269,000 | +2.64% |

The ranges cover medians of paired ratios from the separate-grid, one-grid and repeat sessions where measured. For each session, the reuse estimate divides extra CPU row-order, plan and upload time by median Graph time saved. It is shown when the candidate won a majority of trials and the absolute saving was positive. Cage12 was measured only in the repeat and added about three seconds of CPU preparation. Adaptive natural order improved bcsstk17, email-Eu-core and wiki-Vote, while its ca-GrQc result was effectively flat.

In the direct one-grid repeat, adaptive RCM reduced Graph time compared with BSMR row order by 23.77% on bcsstk17 and 3.97% on email-Eu-core. Both were faster in all 12 conditions and had lower measured setup costs. The ca-GrQc difference was 0.50% and close to the run-to-run variation. With bcsstk17, adaptive RCM maps 11,391 fewer edges to SIMT and uses 69 fewer eligible Tensor Core tiles than plain RCM. The setup estimates favor a static plan reused many times.

At FP16 width 128, Nsight Systems measured one fused kernel per call for each order. The RCM-to-adaptive-RCM kernel medians were **39.938→36.834 µs** on bcsstk17, **6.209→5.793 µs** on email-Eu-core and **19.009→18.496 µs** on wiki-Vote. Each summary contains 32 launches.

[Paired data and setup](summary.csv) · [Nsight kernel summaries](profile/) · [GPU correctness](correctness.txt)

## Reproduce

From the repository root with the [source environment](../../../../../README.md#repository-layout):

```bash
python results/rtx3080/sparse-sddmm/row-order/check_adaptive.py
module=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_row_order_bench
for fixture in bcsstk17.tar.gz email-Eu-core.txt.gz wiki-Vote.txt.gz ca-GrQc.txt.gz; do
  name=${fixture%%.*}
  python -m "$module" --matrix "results/local/spmm-matrices/$fixture" --adaptive-band --adaptive-rcm \
    --out "$name-separate.csv"
  python -m "$module" --matrix "results/local/spmm-matrices/$fixture" --adaptive-band --adaptive-rcm \
    --one-grid --order-seed 719 --out "$name-one.csv"
done
```

The repeat uses one grid, widths 79 and 128, `--order-seed 143`, and adds cage12. For bcsstk17, email-Eu-core and ca-GrQc, it also passes the matching `--bsmr-rows` artifact from the parent directory. To reproduce a profile, use one matrix with `--one-grid --widths 128 --dtypes fp16 --seeds 1 --profile natural` or another enabled method in place of CSV output. Use Nsight Systems with the CUDA profiler API capture range and CUDA Graph node tracing.

[Exact pruning for CPU preparation](preparation-pruning/)
