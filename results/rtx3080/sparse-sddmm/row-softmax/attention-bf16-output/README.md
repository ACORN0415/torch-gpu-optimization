# Direct BF16 output storage for CSR attention

Both paths use BF16 Q, K and V, compute the attention weighted sum in FP32, and return BF16. The direct path converts the accumulator when it stores the output. The matched control stores FP32 with the same mask, feature and value tiles, warp count and row plan, then runs a PyTorch BF16 conversion. The API defaults to FP32 output. The two-pass attention fallback can also store BF16 through unsegmented CSR SpMM. Segmented SpMM keeps FP32 output for its atomic accumulation.

Timing pools 36 batches per clock and method over three processes, with 12 calls averaged per batch. The two methods alternate position in successive batches. Graph timings use CUDA events. Eager timings use synchronized wall time. Incremental warmed eager peaks include the output and any temporary tensors. The resident inputs and metadata, Graph capture pools and allocator reservation are outside that measurement.

The FP32 control passes the original FP64-based reference check. Direct BF16 outputs are compared with the BF16 cast of that control. The benchmark counts bit differences, reports maximum absolute error and permits at most one BF16 encoding step or an absolute difference of 4e-6 near zero. The quality CSV compares BF16 results with the unrounded reference, so it includes the final BF16 rounding error.

| Mask | Graph, direct / cast (µs) | Eager, direct / cast (µs) | Incremental peak, direct / cast (bytes) |
| --- | ---: | ---: | ---: |
| cage12 | 371.88 / 457.68 | 385.60 / 472.14 | 16,777,216 / 50,115,584 |
| Gnutella31 | 57.64 / 104.96 | 102.35 / 133.92 | 8,011,264 / 24,788,480 |
| Wiki-Vote | 57.90 / 66.13 | 113.36 / 138.29 | 1,062,400 / 3,186,688 |

Direct storage reduced Graph latency by 12.5–45.1%, eager time by 18.0–23.6%, and incremental peak allocation by 66.5–67.7%. It was faster in every process for both clocks.

The cage12 and Gnutella31 outputs were bitwise identical to the cast control in all runs. Eleven elements differed across the three Wiki-Vote runs, with a maximum absolute difference of 0.0009765625. A sign-ordered BF16 distance and finite-value check were added to the benchmark validator after timing. The [recheck](recheck/) reruns only accuracy and peak allocation checks with the updated validator. CUDA Graph replay checks covered the two-pass fallback and the online, parallel and compact-slot paths. A follow-up regression test exposed premature rounding of partial softmax maxima in the parallel and compact-slot paths. A controlled fixture returned 0.5 instead of 0.62109375 when the output was BF16. The workspace now stays FP32, and the focused fixture and all four Graph replay paths pass. The timing table uses QK settings without split partials. [Original check log](check.log)

Nsight Systems captured 32 cage12 Graph replays with QK64. The direct path ran one kernel with a median of 374.65 µs. The cast path ran two kernels with a median sum of 459.70 µs. Its conversion kernel took 71.70 µs at the median. [Kernel summaries](profile/)

```bash
for phase in 1 2 3; do
  for fixture in 'cage12.tar.gz attention-qk64-w2-v64-d32' \
                 'p2p-Gnutella31.txt.gz attention-qk64-w2-v64-d32' \
                 'wiki-Vote.txt.gz attention-qk16-w4-v16-d64'; do
    read -r matrix method <<< "$fixture"
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --compare-output "$method" --value-dtype bf16 \
      --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/attention-bf16-output/$matrix-$phase"
  done
done
```
