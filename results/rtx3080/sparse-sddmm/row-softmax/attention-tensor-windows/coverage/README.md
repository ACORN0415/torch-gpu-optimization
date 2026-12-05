# Tensor Core coverage sweep for hybrid CSR attention

The synthetic mask has 4,096 queries and keys, 16 edges per row and 65,536 edges in total. Each coverage point selects a seeded subset of the 256 row windows for local keys. Within each phase, those subsets are nested and the scattered keys and BF16 Q/K/V are fixed. The actual planner selected the requested windows in every run. Changing the local windows also changes key locality, so each hybrid path is compared with packed SIMT on the same mask.

RTX 3080, QK and V width 64, FP32 output. Pooled medians in µs across 36 batches per method and clock and three processes. Each batch averages 12 calls. Each latency cell reports Graph / synchronized eager. The one-grid column runs the same option used in the prior benchmark. At 0% it falls back to SIMT. At 100% it uses the existing four-warp Tensor Core kernel without a SIMT branch. The middle points use the two-warp shared grid.

| Tensor Core coverage | Packed SIMT | Default two-path dispatch | One-grid option | Hybrid plan bytes |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 18.35 / 87.27 | 17.83 / 97.18 | 18.05 / 95.78 | 294,916 |
| 6.25% | 18.85 / 88.07 | 20.65 / 139.60 | 18.51 / 79.33 | 280,644 |
| 25% | 17.75 / 89.14 | 18.18 / 142.14 | 16.08 / 80.04 | 237,828 |
| 50% | 16.85 / 87.56 | 15.74 / 139.35 | 16.21 / 77.83 | 180,740 |
| 75% | 16.98 / 88.45 | 16.38 / 140.00 | 13.31 / 77.32 | 123,652 |
| 100% | 16.08 / 89.06 | 11.35 / 61.34 | 10.62 / 60.56 | 66,564 |

The 25% and 75% points won all three Graph comparisons with packed SIMT. The 6.25% and 50% points won two of three. The one-grid option won each eager comparison at nonzero coverage. Higher coverage does not imply a monotonic latency improvement because both remaining SIMT work and locality change. At zero coverage the hybrid call adds host overhead to the same effective SIMT work. These measurements leave dispatch defaults unchanged.

At all six points the compared paths had the same 1,048,576-byte warmed incremental peak allocation. The plan byte count excludes the feature tensors and original mask. Median hybrid plan preparation and transfer ranged from 4.97 to 8.17 ms. The maximum absolute error against the FP64-based reference was 1.46e-5.

Nsight Systems traced 32 Graph replays per path at 6.25% and 75% coverage. Each launched one kernel. At 6.25% the kernel medians were 14.18 µs for the hybrid and 13.92 µs for packed SIMT. At 75% they were 6.98 and 12.64 µs. [Profiles](profile/)

A CPU-only feasibility check found zero qualifying windows on cage12, Wiki-Vote and email-Eu-core, both in natural row order and with bipartite reverse Cuthill–McKee row order. This check uses the prototype's limits of 16 rows, 32 unique keys and at least 128 edges. It does not measure GPU runtime or preprocessing amortization on those graphs. [Public coverage log](public-coverage.log)

```bash
PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/coverage/public-coverage.py
for phase in 1 2 3; do
  for windows in 0 16 64 128 192 256; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-launch-sweep --clustered-windows "$windows" \
      --value-dtype bf16 --phase "$phase" \
      --out "results/local/attention-window-coverage/windows-$windows-$phase"
  done
done
```
