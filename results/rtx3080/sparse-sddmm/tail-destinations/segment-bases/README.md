# Per-segment SIMT scatter bases for hybrid SDDMM

[한국어](README.ko.md)

`make_hybrid_plan(..., compact_segment_destinations=True)` stores a CSR destination base in each packed row segment descriptor and a uint8 delta per segmented edge. The flat queue keeps its uint16 groups. The segment kernel reads the base with the descriptor and adds it to the byte-sized delta when scattering each FP32 output. Tile assignment, segment lengths, original CSR output order and accumulation stay paired across the experiment.

The planner attempts per-segment encoding when it fits the index ranges and saves space relative to int32 scatter. Each descriptor grows by 4 bytes, so unusually short segments can cost more than fixed groups of 32. When segment encoding is ineligible, the planner tries fixed-group uint16 encoding and uses the original representation if neither encoding fits. Identity scatter uses no destination array.

## RTX 3080 results

The three methods matched bit for bit in 384 workload conditions and in a second 96-condition session. The uint8 format applied to 240 main conditions and all 96 repeat conditions. Both sessions independently checked outputs against FP64 dots and replayed the graph after changing the input and overwriting the output with NaNs. The focused GPU check also passed 24 precision, shape and layout combinations with three launch variants. Independently reviewed SM86 compilation, CPU routing, malformed layouts and the uint8 boundary passed.

| Mask | int32 plan | Group uint16 plan | Segment uint8 plan | Reduction vs int32 |
| --- | ---: | ---: | ---: | ---: |
| bcsstk17 | 3,600,360 B | 3,487,160 B | 3,450,046 B | 4.17% |
| email-Eu-core | 211,450 B | 175,340 B | 160,255 B | 24.21% |
| wiki-Vote | 725,236 B | 540,344 B | 464,954 B | 35.89% |
| cage12 | 17,819,520 B | 14,028,752 B | 12,495,292 B | 29.88% |

The two synthetic mixed masks also saved 29.92–30.74% of the plan compared with int32 at the median. The all-SIMT irregular mask, all-Tensor-Core block mask and ca-GrQc used no scatter array and had identical plan sizes. [cage12 input](https://sparse.tamu.edu/vanHeukelum/cage12)

For workloads where uint8 encoding applied, the session-level medians by precision and grid policy showed **0.80–1.19% lower Graph time** than group uint16 in the main session and **0.78–1.00% lower** in the repeat. The segment method used **0.89–1.35% more Graph time than int32** in the main session and **0.99–1.24% more** in the repeat. Synchronized eager latency varied relative to group uint16. Use the segment option when plan memory is constrained.

In the FP16 width-128 Nsight Systems captures, the SIMT kernel medians for int32, group uint16 and segment uint8 were **16.993, 17.377 and 17.216 µs** on bcsstk17, and **19.458, 20.290 and 19.810 µs** on wiki-Vote. [Nsight summaries](profile/)

[Paired summary](summary.csv) · [FP16](fp16.csv) · [BF16](bf16.csv) · [Repeat FP16](repeat-fp16.csv) · [Repeat BF16](repeat-bf16.csv) · [Correctness](correctness.txt)

## Reproduce

Run from the repository root with the [source environment](../../../../../README.md#repository-layout), using the same named data files as the [fixed-group experiment](../README.md#reproduce):

```bash
python results/rtx3080/sparse-sddmm/tail-destinations/check.py --segment-destinations
module=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_destination_bench
for dtype in fp16 bf16; do
  python -m "$module" --matrix-dir results/local/spmm-matrices --methods int32 compact segment \
    --fixtures mixed:1024 mixed:4096 irregular:4096 block:1024 bcsstk17.tar.gz email-Eu-core.txt.gz ca-GrQc.txt.gz wiki-Vote.txt.gz \
    --widths 32 79 128 257 --dtype "$dtype" --preparations 6 --out "segment-bases-$dtype.csv"
done
```

For the second session use `--fixtures bcsstk17.tar.gz email-Eu-core.txt.gz wiki-Vote.txt.gz cage12.tar.gz --widths 79 128 --order-seed 719`. To profile a method use one matrix, `--widths 128 --dtype fp16 --seeds 1 --grids separate` and `--profile int32`, `--profile compact` or `--profile segment` in place of CSV output. Use the CUDA profiler API capture range and CUDA Graph node tracing in Nsight Systems.
