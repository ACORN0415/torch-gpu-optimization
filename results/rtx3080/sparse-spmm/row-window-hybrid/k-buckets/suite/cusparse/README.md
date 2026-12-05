# Matched Triton and cuSPARSE SpMM

[한국어](README.ko.md)

The cuSPARSE controls call the native CSR SpMM API with zero-based int32 indices, the same row-major FP16 or BF16 operands as Triton, FP32 computation and output, and alpha=1 and beta=0. The three controls are CSR ALG2, CSR ALG3, and CSR ALG3 with preprocessing. ALG2 is cuSPARSE's row-major-oriented variant. Each control keeps its own descriptors and workspace alive through all CUDA Graph replays. The ranker evaluates method selection on each held-out seed after selecting a method separately for Triton and cuSPARSE on the other seeds. [cuSPARSE SpMM API](https://docs.nvidia.com/cuda/archive/12.6.3/cusparse/index.html#cusparsespmm)

The suite records Graph time after setup, separately timed setup, numerical error against an FP64 reference and changed-input replay validation. In library rows, `bytes` is the external device workspace reported by the API. In Triton rows, it is the extra device plan storage. Both exclude the common CSR operands, dense input and output. The tile and residual counts describe the Triton plan.

```bash
python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_suite --matrix-dir results/local/spmm-matrices \
  --out results/local/spmm-cusparse-suite \
  --fixtures mixed-k bcsstk17.tar.gz ca-GrQc.txt.gz email-Eu-core.txt.gz ca-HepTh.txt.gz wiki-Vote.txt.gz \
  --synthetic-shapes 1537x2048 4097x6144 8192x8192 --widths 64 67 128 --dtypes fp16 bf16 --seeds 1 2 3 \
  --methods bucket-gather-w4-n64 bucket-gather-heavy-first-w4-n64 bucket-gather-interleave-w4-n64 \
  bucket-prepared-w2-n64 bucket-prepared-heavy-first-w2-n64 bucket-prepared-interleave-w2-n64 \
  csr cusparse-alg2 cusparse-alg3 cusparse-alg3-prepared
python -m torch_gpu_optimization.sparse.spmm.sparse_spmm_rank_library --suite results/local/spmm-cusparse-suite \
  --out results/local/spmm-cusparse-suite/library-comparison.csv
```

## RTX 3080 results

cuSPARSE 12.5.4, PyTorch 2.14.1+cu126, NVIDIA driver 610.88. The sweep completed 144 matched trials with 10 methods and nine timing batches per method. The maximum initial absolute error against the FP64 reference over all 1,440 method cases was 9.92e-5. Each case also passed changed-input graph replay. Across 48 fixture, width and dtype groups, Triton won all three held-out comparisons in 30 groups and cuSPARSE won all three in 14. The remaining four groups changed winners across seeds.

| Matrix, dtype and width | Triton median (µs) | cuSPARSE median (µs) | Triton held-out wins |
| --- | ---: | ---: | ---: |
| mixed-k 1537×2048, BF16, 67 | 4.03 | 11.23 | 3/3 |
| bcsstk17, FP16, 64 | 14.59 | 24.22 | 3/3 |
| ca-GrQc, FP16, 128 | 51.68 | 27.17 | 0/3 |
| ca-HepTh, FP16, 128 | 186.98 | 163.94 | 1/3 |
| wiki-Vote, FP16, 67 | 88.83 | 23.97 | 0/3 |

The table reports medians of the best settings selected using all three seeds and counts wins from the separate held-out comparisons. [Comparison CSV](library-comparison.csv) · [Raw trials](raw/) · [Source and input hashes](manifest.json)

In separate Nsight Systems captures, the selected Triton and cuSPARSE kernels measured 15.15 and 24.87 µs on bcsstk17, and 44.10 and 29.06 µs on ca-GrQc, respectively. Both pairs used one kernel per call. At width 67 on wiki-Vote, the Triton kernel took 53.27 µs and the library used three kernels with medians of 3.04, 5.57 and 17.89 µs. These captures corroborate the ordering for the selected cases and show the launches involved. [Nsight Systems summaries](profile/)
