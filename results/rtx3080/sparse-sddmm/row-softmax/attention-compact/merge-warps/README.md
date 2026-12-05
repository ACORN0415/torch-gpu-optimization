# Merge warps for compact split-row CSR attention

All runs share BF16 Q/K/V, FP32 partials and output, a compact 32-edge tile plan with cutoff 128, and a four-warp producer. Only the launch warp count of the final reduction changes. RTX 3080 pooled medians over 36 batches per method and clock from three processes. Each batch averages 12 calls.

| Mask | V width | Graph 1 / 2 / 4 warps (µs) | Eager 1 / 2 / 4 warps (µs) |
| --- | ---: | ---: | ---: |
| Wiki-Vote | 64 | 35.75 / 35.75 / 35.67 | 149.40 / 149.37 / 148.48 |
| Wiki-Vote | 67 | 54.39 / 55.21 / 55.29 | 149.88 / 152.90 / 156.11 |
| email-Eu-core | 64 | 20.91 / 20.82 / 20.09 | 145.66 / 144.80 / 144.35 |
| email-Eu-core | 67 | 21.72 / 21.93 / 22.31 | 144.05 / 145.41 / 144.32 |

At width 67, one warp lowered the pooled Graph median by 1.6% on Wiki-Vote and 2.7% on email. It led four warps in all three processes on both masks. At width 64, four warps led both pooled Graph comparisons. The default stays at four warps. Within each fixture, incremental peak allocation was identical across methods. All paths passed the common independent reference check. The maximum one- or two-warp difference from four warps was 5.96e-8.

Nsight Systems traced 32 Graph replays per path on Wiki-Vote. At width 64, merge medians were 2.34, 2.37 and 2.24 µs with one, two and four warps. At width 67, the one- and four-warp merge medians were 2.69 and 3.14 µs, while the common producer medians were 50.44 and 50.32 µs. [Profiles](profile/)

```bash
for phase in 1 2 3; do
  for matrix in wiki-Vote.txt.gz email-Eu-core.txt.gz; do
    for width in 64 67; do
      python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --compare-merge attention-compact32-above128 \
        --value-dtype bf16 --value-width "$width" --phase "$phase" \
        --matrix "results/local/spmm-matrices/$matrix" \
        --out "results/local/attention-merge-warps/$matrix-v$width-$phase"
    done
  done
done
```
