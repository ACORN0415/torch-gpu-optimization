# Row degree split for fused CSR attention

An optional static degree boundary divides the existing bucket plan into two ranges. The low-degree launch uses one warp in this sweep, while the high-degree launch uses four. Both write directly to the FP32 result in original query order. The first launch also initializes empty rows. The split adds no GPU plan storage and creates no probability tensor. A group with zero rows uses no launch unless it is needed to initialize empty rows.

The controls include the full single-launch warp and V tile sweep, probabilities plus natural CSR SpMM, and probabilities plus active-row CSR SpMM. All candidates share the CSR mask, the BF16 Q/K fixtures, and the FP32 V inputs. Q/K and V widths are 64. Timing on RTX 3080 excludes plan preparation and compilation, and includes both launches for a populated split. Each cell pools 48 timing batches from three fresh processes. Each batch averages 12 calls. The timed Graph path measures replay, and the synchronized eager path includes CPU dispatch.

The split, single-kernel and SpMM columns each select the lowest pooled Graph median in their respective family. Each latency cell shows Graph / eager in µs for the selected configuration.

| Mask | Split boundary / V tile | Low / high rows | Split | Single-kernel attention | Probability + SpMM |
| --- | ---: | ---: | ---: | ---: | ---: |
| email-Eu-core | 64 / 16 | 767 / 101 | 20.78 / 118.66 | 24.14 / 80.76 (4 warps, V16) | 23.30 / 135.22 (natural) |
| Gnutella | 16 / 64 | 16,164 / 223 | 90.15 / 121.46 | 103.17 / 111.09 (1 warp, V64) | 108.03 / 138.39 (active) |
| cage12 | 32 / 64 | 130,180 / 48 | 477.27 / 488.78 | 499.24 / 505.90 (2 warps, V64) | 705.41 / 715.07 (active) |

Splitting cut Graph latency by 13.9%, 12.6% and 4.4% versus the fastest single-kernel attention on the three inputs in table order. The selected splits led Graph in each process separately. On email, phase-one Graph timings were substantially higher than the later phases, and the split still led in all three. Eager latency of the selected split rose 46.9% on email and 9.3% on Gnutella against the Graph-selected single-kernel control. On cage12 it fell 3.4%. The split threshold remains explicit. The V16 candidate at boundary 64 is a single-group execution on cage12.

All measured configurations passed against the FP64 accumulation reference with FP32 probabilities. Maximum absolute error was 7.16e-7. The mixed-degree replay check verifies that both groups overwrite a poisoned output after inputs change. All-empty, odd-width, wide tiled and fallback attention checks also passed.

Nsight Systems recorded two kernels per selected split across 32 Graph replays per case. On Gnutella, median summed kernel time fell from 102.28 µs to 89.81 µs, and the low-degree launch used 52 registers per thread versus 255 in the unsplit one-warp kernel. The higher-degree kernel used 64 registers per thread with four warps. On email, median summed time fell from 18.50 µs for the natural SpMM pipeline to 15.25 µs for the split. Kernel sums exclude host and inter-kernel time. [Trace summaries and launch geometry](profile/)

```sh
for phase in 1 2 3; do
  for matrix in email-Eu-core.txt.gz p2p-Gnutella31.txt.gz cage12.tar.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-split-sweep --attention-tile-sweep \
      --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/sddmm-attention-degree-split/$matrix-$phase"
  done
done
```
