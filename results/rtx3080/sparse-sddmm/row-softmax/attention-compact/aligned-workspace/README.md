# Aligned FP32 partial workspace for compact CSR attention

The producer writes a maximum, mass and weighted value vector for each compact edge slot. The original workspace stores those together with stride V width plus two floats. The aligned layout stores value vectors at a stride rounded up to 16 floats, followed by all maximum and mass pairs in the same allocation. Both use FP32 partials and return FP32. The compared paths share BF16 Q/K/V, a 32-edge tile, a split cutoff of 128 and the exact same compact plan.

RTX 3080 pooled medians from 36 batches per method and clock over three processes, with 12 calls per batch. Each value is interleaved / aligned. Logical workspace excludes the result and reusable metadata. Incremental peak includes live allocations during a warmed eager call.

| Matrix | V width | CUDA Graph (µs) | Eager (µs) | Logical workspace (bytes) | Incremental peak (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Wiki-Vote | 64 | 36.01 / 36.01 | 149.88 / 162.92 | 321,024 / 321,024 | 2,445,312 / 2,445,312 |
| Wiki-Vote | 67 | 58.03 / 58.03 | 153.24 / 156.65 | 335,616 / 398,848 | 2,560,000 / 2,622,976 |
| email-Eu-core | 64 | 20.99 / 20.82 | 144.35 / 148.45 | 25,608 / 25,608 | 283,648 / 283,648 |
| email-Eu-core | 67 | 22.40 / 22.14 | 145.25 / 148.38 | 26,772 / 31,816 | 296,960 / 302,080 |

The aligned layout yielded 0.8–1.2% lower pooled Graph time on email and matched Wiki-Vote to two decimal places. Wiki-Vote phase 1 was much slower for both layouts. Synchronized eager regressed 2.2–8.7% across the four pooled comparisons. The maximum difference from the original layout was 8.94e-8, and both layouts passed the same independent reference checks. Interleaved storage remains the default.

Nsight Systems captured 32 Wiki-Vote Graph replays at width 64. Both layouts used two kernels. The median sum was 34.09 µs interleaved and 34.15 µs aligned. Replay checks with BF16 output and width 67 covered padded and compact slots and matched the interleaved FP32 output cast to BF16. The logits 256 and 256.5 regression returned the expected BF16 output in both aligned paths. [Kernel summaries](profile/) · [Check log](check.log)

```bash
for phase in 1 2 3; do
  for matrix in wiki-Vote.txt.gz email-Eu-core.txt.gz; do
    for width in 64 67; do
      python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --compare-workspace attention-compact32-above128 \
        --value-dtype bf16 --value-width "$width" --phase "$phase" \
        --matrix "results/local/spmm-matrices/$matrix" \
        --out "results/local/attention-aligned-workspace/$matrix-v$width-$phase"
    done
  done
done
```
