# One-grid Tensor Core and SIMT CSR attention

One grid places Tensor Core windows first and packed SIMT row tiles and empty-row fill tiles after them. Each CTA executes its assigned branch and writes disjoint output rows. The two-launch controls use the same plan and algorithms in separate kernels. The four-warp single and two-launch pair keeps the warp count of both branches fixed. The default two-launch path uses four warps for Tensor Core and two for SIMT. The single-launch two-warp path uses two in both branches.

The synthetic mixed mask assigns half of its 65,536 edges to Tensor Core windows. Q/K/V are BF16, QK width is 64 and the output is FP32. CUDA Graph events and synchronized eager wall-clock measurements pool 36 batches per method and clock across three processes. Each batch averages 12 calls. Each cell is Graph / eager in µs.

| V width | Packed SIMT | Two launches, 4 TC / 2 SIMT | One launch, 2 warps | Two launches, 4 / 4 | One launch, 4 warps |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 17.41 / 88.13 | 15.53 / 139.51 | 15.66 / 78.96 | 19.84 / 138.45 | 18.42 / 79.15 |
| 67 | 26.24 / 89.70 | 22.44 / 141.68 | 21.12 / 79.72 | 29.31 / 140.98 | 26.92 / 80.36 |

The matched four-warp comparison reduced pooled Graph latency by 7.1% and 8.1%, and eager time by 42.8% and 43.0%, at widths 64 and 67 respectively. The two-warp single launch beat packed SIMT in pooled Graph and eager measurements at both widths. Against the default hybrid it lowered eager by 43.4–43.7%. At width 64 it had a similar pooled Graph median and lost one of the three process comparisons against packed SIMT.

All methods shared the same warmed incremental peak allocation in each fixture. The maximum absolute error against the FP64-based reference was 1.46e-5. Graph replay checks covered mixed active and empty rows, an uncovered empty tail, an all-empty mask and an oversized remainder. The single-launch option falls back to the existing path outside the supported mixed tile sizes. [Check log](check.log)

Nsight Systems captured 32 mixed Graph replays at width 64. The matched four-warp pair used two kernels totaling 15.78 µs per replay at the median versus one kernel at 13.90 µs. The default two-launch configuration totaled 11.75 µs, and the two-warp shared kernel took 9.34 µs. The shared kernels used 48 and 72 registers per thread at four and two warps. The traced kernels reported zero local memory per thread. [Profiles](profile/)

```bash
PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/one-grid/check.py
for phase in 1 2 3; do
  for width in 64 67; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-launch-sweep --window-fixture mixed \
      --value-dtype bf16 --value-width "$width" --phase "$phase" \
      --out "results/local/attention-window-one-grid/mixed-v$width-$phase"
  done
done
```
