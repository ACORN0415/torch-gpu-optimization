# Tensor Core SpMM tiles with trimmed reduction width

[한국어](README.ko.md)

RSH-SpMM compacts the column domain per row window and decodes it through an MMA-sized bitmap stream. This experiment measures the effect of trimming K padding in the repository's Ampere hybrid SpMM. [RSH-SpMM, section 3.2](https://arxiv.org/html/2603.08734v1#S3.SS2)

`bucket_spmm_tile_k(plan)` groups existing 16-row tiles by whether their unique neighbor count fits in 16, 32 or 64 K lanes. Each tile stores only the K lanes for its group. Stable reordering keeps the tile rows, neighbors and weight map together. The hybrid launch computes either the appropriate Tensor Core fragment or the residual CSR row and sends results to their original output rows. A plan with one K size uses that size directly, and a plan without narrow tiles reuses its fixed-width storage as flat views. Prepared weights and compact gather maps both use the trimmed layout.

## RTX 3080 results

Each pair uses identical FP16 CSR values and dense features, FP32 output, and the same tile and residual row assignments. Grouped real inputs use compact clustered plans. The synthetic shared32 and mixed-k masks contain 8,192 rows and 8,192 columns, with one in eight row windows routed to SIMT. The other windows use a shared 32-column neighborhood or a mix of 16, 32 and 64 columns, respectively. Each timing batch replays a 16-call CUDA Graph twice. The table uses pooled medians across 27 batches from three seeds.

| Matrix | Output width | Same configuration | Fixed → trimmed (µs) | Plan bytes |
| --- | ---: | --- | ---: | ---: |
| shared32 | 64 | Prepared W4 N64 | 7.36 → 6.53 | 1,038,080 → 521,984 |
| shared32 | 67 | Prepared W2 N64 | 12.48 → 8.96 | 1,038,080 → 521,984 |
| shared32 | 128 | Prepared W2 N64 | 16.00 → 12.70 | 1,038,080 → 521,984 |
| mixed-k | 64 | Prepared W2 N64 | 6.69 → 5.98 | 1,038,080 → 632,576 |
| mixed-k | 128 | Prepared W2 N64 | 13.82 → 12.29 | 1,038,080 → 632,576 |
| bcsstk17 | 64 | Prepared W2 N64 | 16.06 → 16.22 | 3,332,572 → 3,326,812 |

Prepared shared32 saved 49.7% of plan storage. At width 67 its median latency was 28.2% lower with the matched configuration. Mixed-k used 64, 256 and 128 tiles at K=16, 32 and 64 and saved 39.1% of prepared plan storage. Only five of bcsstk17's 1,404 windows fit into the smaller K widths. The memory savings and speedups therefore vary with the window composition. The broader real-matrix and CTA-order trials are in the [SpMM matrix suite](suite/).

All 702 measured configurations passed FP64 reference and changed-input CUDA Graph checks. The maximum initial absolute error was 1.91e-5. FP16/BF16 GPU checks covered compact maps, prepared weights, packed residual rows, odd-width output, strided buffers, fused bias and ReLU, and both combined and split launch paths. CPU-interpreted and actual SM86 offline compilation checks covered mixed bins with exactly one window in a bin and uniform K specializations. [GPU checks](correctness.txt)

## Nsight Systems

With 32 CUDA Graph nodes per trace, the median combined kernel time for prepared W2 N64 changed from 13.41 to 9.60 µs on shared32 at width 67, and from 11.65 to 10.18 µs on mixed-k at width 67. On bcsstk17 at width 64 it was 17.57 and 17.50 µs. [Kernel summaries](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0. K bucket source `a58f197`. The full suite links the prepared and scheduled variants tested after adding work orders.

```bash
for width in 64 67 128; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_k_bucket_bench --matrix-dir results/local/spmm-matrices \
      --width "$width" --seed "$seed" --out "n$width-seed-$seed.csv"
  done
done
PYTHONPATH=src python results/rtx3080/sparse-spmm/row-window-hybrid/k-buckets/check.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o n67-case0-bucket-prepared-w2-n64 \
  python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_k_bucket_bench --matrix-dir results/local/spmm-matrices \
    --case 0 --width 67 --profile bucket-prepared-w2-n64
nsys stats --report cuda_gpu_kern_sum --format csv n67-case0-bucket-prepared-w2-n64.nsys-rep
```

[Width 64](n64-seed-1.csv) · [Width 67](n67-seed-1.csv) · [Width 128](n128-seed-1.csv)
