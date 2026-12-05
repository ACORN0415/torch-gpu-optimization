# Direct BF16 stores at both SpMM layer boundaries

The two hybrid CSR SpMM layers accumulate and apply bias and ReLU in FP32. They use BF16 sparse values and dense inputs, and return BF16 at both boundaries. The matched final-cast control also stores the intermediate directly in BF16, then materializes an FP32 final activation and converts it in a separate kernel. The both-casts control materializes an FP32 temporary at each boundary. The pitched path pads the intermediate row stride to a multiple of 16. The PyTorch reference retains its FP32 intermediate and casts its final output to BF16.

RTX 3080 pooled medians in µs, reported as CUDA Graph GPU time / synchronized eager wall time. Each clock and method has 36 batches over three processes, with 12 calls averaged per batch.

| CSR mask | Channels | Direct BF16 | Final cast | Both casts | Pitched BF16 | PyTorch reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 67 | 62.55 / 167.56 | 70.14 / 201.28 | 77.40 / 228.76 | 61.36 / 179.71 | 171.26 / 202.87 |
| bcsstk17 | 137 | 100.61 / 171.65 | 114.60 / 205.40 | 127.66 / 230.26 | 100.14 / 181.78 | 377.51 / 411.18 |
| ca-HepTh | 67 | 152.24 / 171.65 | 207.36 / 220.28 | 262.66 / 268.52 | 193.96 / 192.39 | 450.52 / 466.17 |

Direct storage lowered Graph latency by 10.8–26.6% and eager wall time by 16.4–22.1% against the matched final cast. It was faster in every process for both clocks. The benchmark rotates method order, with 12 batches per process across five methods.

| CSR mask and channels | Direct peak (bytes) | Final-cast peak (bytes) | Both-casts peak (bytes) |
| --- | ---: | ---: | ---: |
| bcsstk17, 67 | 2,941,952 | 5,883,392 | 5,883,392 |
| bcsstk17, 137 | 6,013,952 | 12,027,904 | 12,027,904 |
| ca-HepTh, 67 | 18,424,832 | 37,299,200 | 37,299,200 |

These are warmed eager peak tensor allocations above pre-existing tensors and graph pools. Removing the intermediate FP32 temporary alone leaves the same peak in these cases because the final conversion can still overlap its FP32 source with the BF16 output.

All nine runs showed zero bit differences between the direct and explicit cast paths at both boundaries. The pitched path differed in one final element in the width-137 bcsstk17 fixture. The direct path had maximum absolute error of 0.10011 and maximum per-run RMSE of 0.001197 against the unrounded PyTorch FP32 chain.

Nsight Systems traced 32 Graph replays of bcsstk17 at width 137. Direct storage, final cast and both casts used 2, 3 and 4 kernels per replay. Median sums of kernel durations were 100.25, 113.57 and 127.27 µs respectively. The BF16 conversion took approximately 11.74 µs per invocation in both cast controls. [Kernel summaries](profile/)

```bash
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 67' 'bcsstk17.tar.gz 137' 'ca-HepTh.txt.gz 67'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_chain_bench --final-bf16 --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-bf16-final/$matrix-v$width-$phase"
  done
done
```
