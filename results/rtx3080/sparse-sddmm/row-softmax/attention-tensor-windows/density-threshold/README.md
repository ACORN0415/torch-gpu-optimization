# Edge minimum for 128-key hybrid attention on public CSR masks

The Tensor Core key tile remains 128 for every selected window. A plan selects only 16-row windows whose unique keys fit that tile and whose edge count meets the tested minimum. Both QK and V widths are 64, Q/K/V are BF16 and outputs are FP32. The packed SIMT control uses the original CSR mask. Each threshold changes the number and density of accepted Tensor Core windows and the residual SIMT work.

RTX 3080 pooled medians in µs over 36 batches per method and clock across three processes. Each batch averages 12 calls. The bcsstk17 display uses four warps for both the shared grid and packed SIMT. The cage12 display uses two. Other methods and warp counts are in the raw CSVs. Each latency cell is CUDA Graph / synchronized eager.

| Mask | Minimum edges | Selected windows | Edge coverage | Hybrid plan (bytes) | Shared option | Packed SIMT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 128 | 576 | 82.0% | 804,460 | 41.39 / 92.30 | 96.17 / 105.96 |
| bcsstk17 | 256 | 540 | 80.3% | 808,144 | 43.01 / 94.07 | 96.21 / 105.60 |
| bcsstk17 | 512 | 431 | 70.7% | 895,640 | 51.07 / 95.64 | 96.17 / 106.18 |
| cage12 | 128 | 1,155 | 9.1% | 9,248,612 | 516.27 / 530.43 | 384.81 / 391.08 |
| cage12 | 192 | 94 | 0.95% | 9,161,332 | 546.52 / 555.74 | 381.18 / 390.30 |
| cage12 | 256 | 0 | 0.0% | 9,171,972 | 381.27 / 395.67 | 381.36 / 394.57 |

At bcsstk17, minimum 128 led the other hybrid settings in all three Graph processes. Raising the minimum to 512 moved more edges into the residual CSR and increased logical plan size by 11.3%. At cage12, minimum 192 reduced the number of selected windows without closing the gap to packed SIMT. Minimum 256 ran the SIMT fallback, so that row is a fallback control. The parameter remains explicit and defaults to 128.

The compared shared and packed paths had equal incremental warmed eager allocation within each matrix. Plan storage and preparation were tracked separately. All paths passed the common FP64-based reference check, with maximum absolute error 1.53e-5.

Nsight Systems traced 32 Graph replays per setting. Each used one GPU kernel. bcsstk17 medians were 39.89 and 49.68 µs at minimums 128 and 512. On cage12, the medians were 528.42 and 556.32 µs at 128 and 192, and 387.38 µs for the 256 SIMT fallback. [Profiles](profile/)

```bash
for phase in 1 2 3; do
  for case in 'bcsstk17 128' 'bcsstk17 256' 'bcsstk17 512' 'cage12 128' 'cage12 192' 'cage12 256'; do
    read -r matrix minimum <<< "$case"
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-launch-sweep --window-key-tile 128 \
      --window-min-edges "$minimum" --value-dtype bf16 \
      --matrix "results/local/spmm-matrices/$matrix.tar.gz" --phase "$phase" \
      --out "results/local/attention-window-density/$matrix-min$minimum-$phase"
  done
done
```
