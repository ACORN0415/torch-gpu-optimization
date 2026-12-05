# Parallel edge tiles for high-degree CSR attention

For each long row, independent CTAs write tile maxima, masses and normalized FP32 value vectors. A second kernel combines the partial outputs using their softmax mass after rescaling to the row maximum. Only long-row bands use workspace, with one slot per tile of the padded degree. Short rows and empty-row initialization share the first launch. The parallel schedule is optional.

The RTX 3080 comparison uses BF16 Q/K and FP32 V, all widths 64. The matched controls use the same edge tiles, QK tile 32, V handling, warp count, packing limit and reusable plans. Graph latency includes both captured kernels. Eager latency also includes Python dispatch and temporary allocation. The three processes use 12 calls per timing batch.

Times below are pooled Graph / eager medians in µs. The 13 Wiki-Vote methods contributed 39 batches per clock per method. The 22 email methods contributed 66.

| Mask | Edge tile | Matched online | Parallel and merge | Workspace bytes before rounding |
| --- | ---: | ---: | ---: | ---: |
| Wiki-Vote | 32 | 58.20 / 104.00 | 39.08 / 130.27 | 928,224 |
| Wiki-Vote | 64 | 50.18 / 104.75 | 40.36 / 130.04 | 362,208 |
| Wiki-Vote | 128 | 55.04 / 103.13 | 40.11 / 132.09 | 111,936 |
| email-Eu-core | 32 | 21.03 / 98.95 | 18.65 / 131.48 | 217,536 |
| email-Eu-core | 64 | 17.41 / 99.14 | 17.83 / 132.11 | 62,832 |
| email-Eu-core | 128 | 18.94 / 99.14 | 17.15 / 132.89 | 8,976 |

Wiki-Vote tile 32 won Graph in all three processes and cut latency by 22.1% against the fastest single-kernel online schedule. Tile 128 used 87.9% less workspace than tile 32 and was 2.6% slower in Graph. Parallel tile 32 raised Wiki-Vote incremental PyTorch peak allocation from 2,124,288 to 3,052,544 bytes, including the output and allocator rounding. Tile 128 peaked at 2,236,416 bytes. Email's fastest parallel median was 1.5% ahead of the fastest online median in Graph, and their ranking varied by process. The separate merge increased eager latency on both masks.

All configurations passed reference checks with maximum absolute error 5.96e-7. CUDA Graph replay with changed inputs and a poisoned result passed for the 32-edge parallel path across partial tiles, odd widths and empty rows. A replay with V equal to 2e38 also passed.

Nsight Systems captured 32 Wiki-Vote Graph replays per path. The online path had one kernel at 48.38 µs median. The parallel tile-32 path used two kernels at 34.59 and 3.23 µs median, with a median sum of 37.82 µs. Tile 128 used two kernels whose median sum was 38.39 µs. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  for matrix in wiki-Vote.txt.gz email-Eu-core.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-parallel-sweep \
      --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/sddmm-attention-parallel/$matrix-$phase"
  done
done
```
