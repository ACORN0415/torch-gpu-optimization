# Variable key tile widths in hybrid CSR attention

Fixed and adaptive plans select the same 16-row windows, each with at least 128 edges and at most 128 distinct keys. The adaptive plan assigns a 32-, 64- or 128-key tile to each window, choosing the smallest one that holds its keys. It stores the groups in contiguous slices of the flat key and bitmap buffers. A shared grid dispatches all selected tile widths and the SIMT remainder in one launch. The separate path launches each populated Tensor Core group separately after the SIMT remainder.

The synthetic fixture alternates 32-, 64- and 128-key windows with scattered windows. Across every phase, each adaptive Tensor Core group held 64 windows and the three groups covered 49,152 of 65,536 edges. On bcsstk17 the adaptive plan selected 28 windows with 64 keys and 548 with 128, covering the same 351,436 edges as the fixed plan. Both fixtures use BF16 Q/K/V, width 64 and FP32 outputs.

RTX 3080 pooled medians over 36 batches per method and clock from three processes. Each batch averages 12 calls. The single-grid comparison uses four warps for both paths.

| Fixture | Graph, fixed / adaptive (µs) | Eager, fixed / adaptive (µs) | Logical plan, fixed / adaptive (bytes) |
| --- | ---: | ---: | ---: |
| Variable-key synthetic | 17.41 / 16.68 | 81.81 / 80.09 | 234,244 / 172,804 |
| bcsstk17 | 41.30 / 41.09 | 95.55 / 93.47 | 804,460 / 793,708 |

The adaptive plan cut metadata by 26.2% on synthetic and 1.3% on bcsstk17. Graph latency fell 4.2% and 0.5%, respectively. The synthetic adaptive path won two of three Graph comparisons. With separate launches, adaptive eager regressed from 143.32 to 200.91 µs on synthetic and from 154.36 to 185.62 µs on bcsstk17. Warmed incremental allocation was equal across the compared layouts. The fixed layout remains the default.

Nsight Systems captured 32 synthetic Graph replays per layout. Each used one four-warp hybrid kernel. The median was 13.20 µs for fixed and 12.03 µs for adaptive. Both reported 72 registers and zero local memory per thread. [Kernel summaries](profile/)

The largest absolute difference from the FP64-based reference was 1.36e-5. A focused Graph replay test covered all three groups in one plan, reordered window placement, multiple bitmap words, odd QK/V widths and both active and empty SIMT tail rows. [Check log](check.log)

```bash
PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/variable-key-tiles/check.py
for phase in 1 2 3; do
  layouts=(fixed adaptive)
  if [ "$phase" -eq 2 ]; then layouts=(adaptive fixed); fi
  for input in bcsstk17 synthetic; do
    input_args=(--window-fixture variable-keys)
    if [ "$input" = bcsstk17 ]; then
      input_args=(--matrix results/local/spmm-matrices/bcsstk17.tar.gz)
    fi
    for layout in "${layouts[@]}"; do
      options=()
      if [ "$layout" = adaptive ]; then options=(--window-adaptive-keys); fi
      python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-launch-sweep --window-key-tile 128 \
        --value-dtype bf16 "${input_args[@]}" "${options[@]}" --phase "$phase" \
        --out "results/local/attention-variable-keys/$input-$layout-$phase"
    done
  done
done
```
