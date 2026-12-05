# Direct BF16 output for compact split-row CSR attention

The two paths use the same compact edge plan, BF16 Q/K/V, 32-edge tiles and a split cutoff of 128. Partial maxima, softmax masses and value vectors are FP32. The direct path converts the merged output to BF16 at its final store. The cast path stores the merged output in FP32, then converts it with a separate PyTorch kernel.

RTX 3080 pooled medians over 36 batches per path and clock in three processes. Each batch averages 12 calls. The timing columns list direct / cast in µs. The allocation column lists incremental warmed eager peaks in bytes. Input and static plan storage and CUDA Graph pools are excluded.

| Mask | CUDA Graph | Synchronized eager | Peak allocation |
| --- | ---: | ---: | ---: |
| Wiki-Vote | 36.35 / 39.68 | 142.82 / 175.86 | 1,383,424 / 3,186,688 |
| email-Eu-core | 20.69 / 22.40 | 146.23 / 172.26 | 155,136 / 386,560 |

Direct storage led in all three processes for each Graph and eager comparison. Graph latency fell 8.4% and 7.6%, respectively. Eager fell 18.8% and 15.1%. Allocation peaks fell 56.6% and 59.9%. The direct path still allocates the FP32 partial workspace.

The FP32 control passed the FP64-based reference check. The email outputs matched the cast bitwise. Wiki-Vote differed in eight elements over three runs, with maximum absolute difference 0.0009765625. One difference spanned multiple BF16 values with absolute difference at most 4e-6. All other nonzero differences were at most one BF16 step.

Nsight Systems traced 32 Graph replays on Wiki-Vote. Direct storage ran two kernels, and the cast path ran three. Median summed kernel durations were 34.46 and 37.87 µs. The separate cast took 2.56 µs at the median. [Kernel summaries](profile/)

```bash
python -c 'from torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench import check_bf16_parallel_output; check_bf16_parallel_output()'
for phase in 1 2 3; do
  for matrix in wiki-Vote.txt.gz email-Eu-core.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --compare-output attention-compact32-above128 --value-dtype bf16 \
      --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/attention-bf16-compact-output/$matrix-$phase"
  done
done
```
