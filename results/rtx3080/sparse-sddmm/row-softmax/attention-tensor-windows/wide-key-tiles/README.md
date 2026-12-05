# Wide Tensor Core key tiles on public CSR masks

The window planner still requires 16 rows and at least 128 CSR edges. This sweep raises the key limit to 64 or 128 and stores each row mask in two or four 32-bit words. The selected windows use fixed-size Tensor Core tiles, so increasing the key limit also increases work on masked lanes. The inputs use public SuiteSparse sparsity patterns, seeded BF16 Q/K/V at width 64 and FP32 outputs.

RTX 3080 pooled medians from 36 batches per method and clock across three processes. Each batch averages 12 calls. All comparisons reuse the prepared mask and plans. Latency cells show Graph / synchronized eager in µs.

| Mask and key tile | Eligible windows | Edges covered | Tile occupancy | Packed SIMT | Hybrid, separate launches | Hybrid, one grid |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bcsstk17, 64 | 28 | 9,251 (2.2%) | 32.3% | 95.92 / 106.22 | 97.45 / 152.83 | 95.62 / 104.73 |
| bcsstk17, 128 | 576 | 351,436 (82.0%) | 29.8% | 95.96 / 108.44 | 44.20 / 154.44 | 41.39 / 96.94 |
| cage12, 128 | 1,155 | 185,275 (9.1%) | 7.8% | 379.09 / 392.84 | 375.51 / 392.48 | 517.89 / 528.86 |

The bcsstk17 comparison uses four warps in every path. The cage12 comparison uses two-warp packed SIMT, two-warps SIMT plus four-warps Tensor Core in the separate path, and two warps in the shared grid. The cage12 run predates the four-warp SIMT control added for the bcsstk17 repeat. All raw methods are included in the CSVs.

The bcsstk17 128-key shared grid reduced Graph latency 56.9% and eager time 10.6% against matched packed SIMT. The Graph win held in all three processes. At 64 keys the matched timings were similar. On cage12 the wider shared grid regressed, and the separate hybrid was close to packed SIMT. Tile occupancy and coverage both differed across these masks.

If each path retains only its own metadata, bcsstk17's original CSR and SIMT plan require 1,802,396 bytes and the 128-key hybrid plan uses 804,460 bytes. The benchmark holds both plans resident. Incremental peak allocation was the same within each fixture. The 128-key bcsstk17 hybrid plan took 33.38 ms at the median to build and upload before timing.

Nsight Systems captured 32 bcsstk17 128-key Graph replays per path. Each used one GPU kernel. The four-warp shared grid median was 39.73 µs and the matched SIMT median was 95.55 µs. Both reported 96 registers and zero local memory per thread. [Profiles](profile/)

The maximum absolute error across measured paths was 1.53e-5 against the FP64-based reference. Graph replay checks exercised 32, 64 and 128 keys, high bits in each mask word, multiple empty rows and odd QK/V widths. [Check log](check.log)

```bash
PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/wide-key-tiles/check.py
for phase in 1 2 3; do
  for case in 'bcsstk17 64' 'bcsstk17 128' 'cage12 128'; do
    read -r matrix keys <<< "$case"
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-launch-sweep --window-key-tile "$keys" --value-dtype bf16 \
      --matrix "results/local/spmm-matrices/$matrix.tar.gz" --phase "$phase" \
      --out "results/local/attention-window-wide/$matrix-k$keys-$phase"
  done
done
```
