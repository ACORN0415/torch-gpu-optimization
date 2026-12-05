# Compact SIMT scatter destinations for hybrid SDDMM

[한국어](README.ko.md)

A hybrid SDDMM plan stores the original CSR destination of each SIMT edge. `make_hybrid_plan(..., compact_destinations=True)` tries to encode groups of up to 32 destinations as one int32 base plus uint16 deltas. The flat and segmented queues begin separate groups because the physical position can jump backwards at the boundary. Each base is the minimum destination in the group, so non-monotone groups still reconstruct exactly. Groups wider than 65,535 CSR positions or encodings that do not save bytes use int32. Pure SIMT identity scatter needs no separate destination array.

The GPU decodes the destination just before the original CSR store. The SIMT and Tensor Core task partition, CTA geometry, feature inputs, FP32 arithmetic and output order are paired between methods. Both fixed launch styles are covered, with separate or unified Tensor Core and SIMT grids. The default planner parameter uses int32.

## RTX 3080 results

The benchmark ran 384 paired workloads across four synthetic masks, four public matrices, four feature widths, three seeds, FP16/BF16 and separate/one-grid launch policies. The integer and compact paths were bit-identical before and after changed-input CUDA Graph replay. The largest absolute error against the independent FP64 reference was 0.000086.

| Mask | Whole plan bytes saved | Median Graph time change |
| --- | ---: | ---: |
| bcsstk17 | 113,200 (3.14%) | +1.32% |
| email-Eu-core | 36,110 (17.08%) | +2.47% |
| wiki-Vote | 184,892 (25.49%) | +3.01% |
| Synthetic mixed 1,024 × 1,024 | 15,108–15,130 (23.05% median) | +1.45% |
| Synthetic mixed 4,096 × 4,096 | 61,196–61,210 (23.20% median) | +2.64% |

The table pools paired ratios across widths, seeds, data types and grid policies for each mask. Across the 240 pairs that used the compact encoding, the median Graph increase within each data type and grid policy was 1.65–2.16%, and synchronized eager increased 0.89–1.66%. The three remaining masks used the same representation in both arms. Compression trades time for memory and is available as a planner option.

At width 128, Nsight Systems recorded SIMT kernel medians of 17.184→17.568 µs for bcsstk17 and 19.392→20.256 µs for wiki-Vote. The Tensor Core kernel medians moved by at most 0.001 µs in those captures. [Summary](summary.csv) · [FP16 raw data](fp16.csv) · [BF16 raw data](bf16.csv) · [Nsight kernel summaries](profile/) · [Correctness](correctness.txt)

## Reproduce

From the repository root with the [source environment](../../../../README.md#repository-layout):

```bash
python results/rtx3080/sparse-sddmm/tail-destinations/check.py
module=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_destination_bench
for dtype in fp16 bf16; do
  python -m "$module" --matrix-dir results/local/spmm-matrices \
    --fixtures mixed:1024 mixed:4096 irregular:4096 block:1024 bcsstk17.tar.gz email-Eu-core.txt.gz ca-GrQc.txt.gz wiki-Vote.txt.gz \
    --widths 32 79 128 257 --dtype "$dtype" --out "tail-destinations-$dtype.csv"
done
```

The GPU check covers flat, segmented, packed and identity tails with three launch modes, FP16/BF16, pitched input views and changed-input CUDA Graph replay on a side stream. It also verifies invalid plan rejection and guards around the output buffer.

For the profiled graphs, select one matrix and use `--widths 128 --dtype fp16 --seeds 1 --grids separate --profile int32` or `--profile compact` instead of CSV output. Use the CUDA profiler API capture range and CUDA Graph node tracing in Nsight Systems.

[Scalar flat-queue base-load experiment](scalar-flat-base/)

[Per-segment uint8 decoder](segment-bases/)
