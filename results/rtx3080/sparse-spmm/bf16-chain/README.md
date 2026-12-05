# BF16 activation storage across two hybrid SpMM layers

Two square CSR layers reuse the same topology with independently generated BF16 values scaled by inverse square-root row degree. Both apply bias and ReLU. The hybrid controls share the same row plan, BF16 inputs and BF16 intermediate activation, and return FP32 final outputs. The direct path writes BF16 from the first layer, while the explicit cast path materializes the FP32 intermediate first. The pitched path writes BF16 with row stride rounded to a multiple of 16 and passes it directly to the next layer. The PyTorch FP32 reference also uses the same quantized inputs and weights, with FP32 arithmetic and no intermediate rounding.

RTX 3080, pooled medians in µs from 36 batches per clock and method across three processes, averaging 12 calls per batch. Each cell gives Graph / synchronized eager latency.

| Mask | Channels | Direct BF16 | Explicit cast | Pitched BF16 | PyTorch FP32 reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 67 | 64.51 / 169.80 | 72.19 / 198.76 | 62.89 / 174.73 | 171.31 / 200.53 |
| bcsstk17 | 137 | 102.57 / 171.10 | 116.22 / 203.88 | 102.49 / 178.29 | 369.71 / 398.37 |
| ca-HepTh | 67 | 167.00 / 179.64 | 223.32 / 228.51 | 207.57 / 205.61 | 407.13 / 421.76 |

Direct contiguous storage cut Graph latency by 10.6%, 11.7% and 25.2% versus the matched cast. Eager improved 14.6%, 16.1% and 21.4%. Pitched storage helped the first bcsstk17 Graph case and hurt ca-HepTh. The PyTorch FP32 timings differ in kernel and intermediate precision, and serve as context.

Warmed incremental tensor peaks were equal for direct contiguous storage and explicit cast, at 5,321,216, 9,668,096 and 28,086,784 bytes in table order. At the peak the second layer's FP32 output can overlap the BF16 intermediate, so eliminating the converter does not necessarily lower end-to-end peak allocation. Pitched storage raised the measured ca-HepTh peak to 30,633,472 bytes. Common tensors and Graph capture pools are excluded.

The directly stored intermediate had zero bit differences against the explicit cast in all nine runs. Final outputs matched that control numerically at every element. Against the same PyTorch FP32 chain with no BF16 activation boundary, direct BF16 had a maximum absolute difference of 0.0421 and a maximum per-run RMSE of 0.000846. Against PyTorch with a BF16 intermediate, the maximum absolute difference was 0.00733. The pitched variant changes the second kernel's load layout and can change floating-point accumulation order.

Nsight Systems traced 32 Graph replays per width-67 path. The direct chain used two kernels, compared with three for the cast chain. Median sums of kernel durations fell from 70.42 to 63.56 µs on bcsstk17 and from 226.12 to 170.50 µs on ca-HepTh. The removed conversion kernel took 5.34 and 39.97 µs median respectively. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 67' 'bcsstk17.tar.gz 137' 'ca-HepTh.txt.gz 67'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_chain_bench --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-bf16-chain/$matrix-v$width-$phase"
  done
done
```
