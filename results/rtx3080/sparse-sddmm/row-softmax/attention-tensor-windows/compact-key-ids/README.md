# Compact key IDs and plan reuse for Tensor Core CSR attention

The bcsstk17 mask selects 576 windows and 351,436 edges with a 128-key tile. Both hybrid plans use the same windows and launch four-warp Tensor Core and SIMT work in one grid. The compact variant stores only Tensor Core key IDs in signed int16 when every selected ID fits. The -1 padding marker and int32 residual CSR are preserved. The packed SIMT control uses four warps and the same BF16 Q/K/V, width 64 and FP32 output.

RTX 3080 medians across five process pairs. Steady timings pool 60 batches per method and clock, averaging 12 calls per batch. Timings for the SIMT control are taken from the int16 process set. Setup is synchronized CPU plan building and GPU transfer. Packed setup includes its original CSR upload and bucket setup. Each hybrid setup includes its own residual CSR and plan transfer.

| Method | Logical hybrid plan (bytes) | Plan setup (ms) | Graph (µs) | Eager (µs) |
| --- | ---: | ---: | ---: | ---: |
| Packed SIMT | — | 1.82 | 95.87 | 106.08 |
| Hybrid, int32 keys | 804,460 | 23.10 | 41.30 | 94.30 |
| Hybrid, int16 keys | 657,004 | 23.38 | 40.96 | 93.88 |

The int16 plan saves 147,456 bytes (18.3%) compared with int32. Incremental warmed eager peak allocation was 2,809,344 bytes on all paths, excluding resident plan tensors. Nsight Systems recorded one kernel per replay and medians of 39.51 µs for int32 and 39.52 µs for int16 across 32 replays each. Both used 96 registers and zero local memory per thread. [Profiles](profile/)

For int16 versus packed SIMT, the median paired setup difference was 21.62 ms. Dividing that by the pooled per-call savings estimates about 394 Graph replays or 1,772 eager calls to recover the extra setup cost. The Graph estimate excludes one-time graph capture and uses GPU event latency. Both estimates assume host CSR at the start, resident feature tensors, compiled kernels and one plan kept for the whole workload. One int32 Graph phase showed increased latency for both methods. It is retained in the CSVs.

The absolute reference error across measured paths was at most 1.36e-5. The focused check confirms mixed Graph replay with a selected key at 32,767 and correct int32 fallback at 32,768. It also covers an out-of-range key that belongs only to the residual CSR. [Check log](check.log)

## Measured setup plus eager reuse

A second benchmark built a new host plan and uploaded it, then ran a batch of eager calls with one synchronization after the batch. Q/K/V were already resident and both kernels were warmed before timing. The table gives the median end-to-end wall time across six process pairs, alternating method order.

| Calls per new plan | Packed SIMT (ms) | Int16 hybrid (ms) | Hybrid wins |
| ---: | ---: | ---: | ---: |
| 512 | 52.51 | 70.01 | 0 / 6 |
| 2,048 | 197.40 | 199.33 | 2 / 6 |
| 4,096 | 397.92 | 379.49 | 5 / 6 |

The measured 2,048-call comparison is near parity. The 4,096-call point reduced pooled median wall time by 4.6%. These batches use a different synchronization cadence from the 12-call steady-state test, so the estimated eager crossover is only a guide.

```bash
PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/compact-key-ids/check.py
for phase in 1 2 3 4 5; do
  layouts=(int32 int16)
  if [ "$((phase % 2))" -eq 0 ]; then layouts=(int16 int32); fi
  for layout in "${layouts[@]}"; do
    options=()
    if [ "$layout" = int16 ]; then options=(--window-compact-keys); fi
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-launch-sweep --window-key-tile 128 \
      --value-dtype bf16 "${options[@]}" --matrix results/local/spmm-matrices/bcsstk17.tar.gz \
      --phase "$phase" --out "results/local/attention-window-compact-keys/$layout-$phase"
  done
done
for phase in 1 2 3 4 5 6; do
  PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/compact-key-ids/reuse.py \
    --matrix results/local/spmm-matrices/bcsstk17.tar.gz --phase "$phase" \
    --out "results/local/attention-window-compact-keys/reuse-$phase.csv"
done
```
