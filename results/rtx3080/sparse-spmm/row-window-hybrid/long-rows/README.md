# Selective long CSR row scheduling on RTX 3080

[한국어](README.ko.md)

Two opt-in paths shorten the serial reduction for long CSR residual rows. The always-combined variant uses a wider K tile (16, 32 or 64 entries) for rows at or above the chosen degree threshold. It uses one CTA per row and output tile and needs no extra workspace. The segmented variant divides selected residual rows into fixed-size pieces, computes one FP32 partial per piece and output column, then reduces the partials before applying bias, ReLU and the output cast. The segmented planner preserves Tensor Core tiles and packed short rows, and falls back to the original hybrid launch when there are no eligible rows or its scratch exceeds the configured limit.

RoDe divides work into regular and remainder kernels and uses atomics for eligible partial outputs. The authors' CUDA artifact compiled for SM86 and exposes FP32 and FP64 interfaces. The measured Triton experiment uses FP16 or BF16 inputs, an FP32 partial buffer and a deterministic final reduction. RSH-SpMM and Swift also motivate separating workloads with different degrees of regularity. [RoDe paper](https://craft.cs.tsinghua.edu.cn/publication/a-row-decomposition-based-approach-for-sparse-matrix-multiplication-on-gpus/) · [RoDe CUDA source](https://github.com/CRAFT-THU/RoDe/blob/f446e29802015df3d2fd9cc904f4cbe0cce97f3a/RoDe_SpMM/RoDeSpmm.cu) · [RSH-SpMM](https://arxiv.org/html/2603.08734v1#S3.SS3.SSS3) · [Swift](https://2026.hpca-conf.org/details/hpca-2026-main-conference/42/Swift-High-Performance-Sparse-Dense-Matrix-Multiplication-on-GPUs)

## Performance

The repeated suite covered 114 trials across synthetic dimensions 513×1024, 2048×8192 and 8192×16384, three public matrices, widths 32, 64, 67 and 128, FP16 and BF16, and three seeds per case. Each measured method ran nine randomized CUDA Graph timing batches on the same FP32 output buffer. All 1,206 method cases passed the FP64 comparison and changed-input replay checks. In a separate test with dyadic inputs, 26 case-method pairs matched the reference exactly, including pitched output guards, packed rows, all-long rows and 78 changed-input graph replays. [GPU checks](correctness.txt)

| FP16 input and width | Best ordinary combined (µs) | Best wider K (µs) | Best segmented (µs) | Best cuSPARSE (µs) |
| --- | ---: | ---: | ---: | ---: |
| Skewed 513×1024, 64 | 13.50 | 10.34 | 6.18 | 10.85 |
| Skewed 2048×8192, 32 | 38.98 | 22.94 | 6.59 | 14.24 |
| Skewed 8192×16384, 128 | 123.42 | 72.93 | 20.77 | 48.86 |
| wiki-Vote, 32 | 14.66 | 11.04 | 13.44 | 20.86 |
| wiki-Vote, 67 | 59.30 | 45.47 | 46.02 | 23.81 |
| email-Eu-core, 32 | 6.05 | 4.74 | 8.48 | 10.75 |

Each table entry is the median of three per-seed medians for the fastest fixed setting in that family. Heavy-first is another one-launch control in the CSV. On wiki-Vote at width 32 its median was 12.13 µs. Segmentation wins on these severe synthetic tails. Wider K is useful for some real inputs at width 32 and avoids the extra kernels. The library remained fastest on wiki-Vote at widths 67 and 128. Uniform controls favor the ordinary path. Selection remains opt-in. The skewed 2048×8192 width-32 segmented setting divides 8 rows into 244 pieces and uses 31,232 bytes of FP32 workspace plus 2,024 bytes of explicit plan metadata.

Separate Nsight Systems captures measured 40.29 µs for the regular skewed width-32 kernel and 24.00 µs for wider K. The segmented call used three kernels with medians of 1.98 µs for the regular work, 2.56 µs for partials and 1.82 µs for the reducer. On wiki-Vote width 32, the wider K=16 kernel changed the median from 15.18 to 11.36 µs with a single launch. [Kernel summaries](profile/)

## Reproduce

Run from the repository root with the [source environment](../../../../../README.md#repository-layout).

```bash
python results/rtx3080/sparse-spmm/row-window-hybrid/long-rows/check.py
for dtype in fp16 bf16; do
  python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_long_rows_bench \
    --matrix-dir results/local/spmm-matrices \
    --matrices uniform skewed wiki-Vote.txt.gz email-Eu-core.txt.gz ca-HepTh.txt.gz \
    --threshold 128 --widths 32 67 128 --dtype "$dtype" --out "threshold128-$dtype.csv"
done
for shape in '513 1024' '8192 16384'; do
  read -r rows cols <<< "$shape"
  python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_long_rows_bench \
    --matrices uniform skewed --shape "$rows" "$cols" --threshold 256 \
    --widths 64 128 --out "threshold256-fp16-${rows}x${cols}.csv"
done
```

The sweep JSON files preserve the source hashes from the flat source worktree used for the measurements. The package layout moved while these trials were running. [FP16 raw](threshold128-fp16.csv) · [BF16 raw](threshold128-bf16.csv) · [513×1024 raw](threshold256-fp16-513x1024.csv) · [8192×16384 raw](threshold256-fp16-8192x16384.csv)
