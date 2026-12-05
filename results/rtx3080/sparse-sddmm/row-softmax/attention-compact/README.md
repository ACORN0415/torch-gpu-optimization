# Exact edge slots for parallel CSR attention

A fixed-mask plan computes each selected row's slot count from its actual degree. The first kernel maps each slot back to its row and tile. The merge reads only that row's slots, with a masked reduction sized for the band. The plan adds two reusable CUDA int32 arrays and leaves the number of kernels unchanged. Its CPU preparation and upload are measured outside steady-state timing.

RTX 3080, BF16 Q/K and FP32 values, widths 64. Comparisons match the edge tile, cutoff, QK tile, warp count and input plan. Graph latency includes the partial and merge kernels. Synchronized eager latency includes dispatch and allocation. Three processes used 12 calls per timing batch.

Each latency cell is Graph / eager in µs. Logical byte counts exclude the common output and row bucket plans.

| Mask | Edge tile / cutoff | Padded workspace | Exact workspace + metadata | Padded latency | Exact latency |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wiki-Vote | 32 / 128 | 447,744 | 321,024 + 5,500 | 36.86 / 133.98 | 35.33 / 141.00 |
| Wiki-Vote | 64 / 256 | 99,264 | 69,960 + 1,224 | 38.40 / 135.81 | 38.57 / 140.74 |
| email-Eu-core | 32 / 128 | 35,904 | 25,608 + 456 | 19.12 / 135.12 | 19.63 / 141.91 |
| email-Eu-core | 64 / 256 | 2,112 | 1,584 + 32 | 18.35 / 136.45 | 18.69 / 142.30 |

Wiki-Vote tile 32 reduced logical workspace plus metadata by 27.1% and Graph time by 4.2%. It led the matched padded path in all three processes. Incremental PyTorch tensor peak fell from 2,572,288 to 2,445,312 bytes, excluding the reusable metadata from both peaks. Preparing and uploading the exact plan took 546–661 µs in these processes. The eager median increased by 5.2%. The Wiki-Vote tile-64 comparison and both email comparisons traded Graph time for smaller working sets.

Nsight Systems traced 32 Wiki-Vote Graph calls with tile 32. Exact slots reduced the first grid from 3,809 to 3,329 CTAs and the median sum of the two kernels from 35.52 to 34.10 µs. The merge grid remained 158 rows at 2.27 µs median. [Kernel summaries](profile/)

Maximum absolute reference error was 5.96e-7. Replay covered mixed bands, multiple split rows with different lengths, odd widths, empty rows and large finite V. A valid empty slot plan produced exactly the same output as the plain path. The timing artifacts carry their source commit per process. The follow-up empty-plan validation change does not affect these nonempty benchmark fixtures.

```sh
for phase in 1 2 3; do
  for matrix in wiki-Vote.txt.gz email-Eu-core.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-compact-sweep \
      --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/sddmm-attention-compact/$matrix-$phase"
  done
done
```

[Direct BF16 output with FP32 partials](bf16-output/)

[Aligned FP32 partial workspace comparison](aligned-workspace/)

[Final reduction warp count](merge-warps/)
