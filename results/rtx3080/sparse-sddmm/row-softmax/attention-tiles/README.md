# Warp and value tile sweep for CSR attention

Each CTA computes a row's probabilities once, then reuses them across V column tiles. The existing degree buckets still choose the number of edges processed per CTA. Warp count applies to the whole launch, including CTAs assigned to empty rows. Both knobs are optional and preserve the default four-warp, full-width path.

RTX 3080, BF16 Q/K width 64, FP32 V widths 64 and 128. Each method used the same queries, keys, values and CSR mask as the active-row SpMM pipeline. Warm Graph event and synchronized eager wall latency exclude compilation and row-plan preparation. Each method and clock has 36 timing batches pooled from three processes, with 12 calls averaged per batch.

Each latency cell gives Graph / eager time in µs. The selected candidate is the lowest Graph median within the sweep for each fixture.

| Mask | V width | Selected warps × V tile | Four warps, full V tile, fused empty fill | Selected fused attention | Probabilities + active SpMM |
| --- | ---: | ---: | ---: | ---: | ---: |
| p2p-Gnutella31 | 64 | 1 × 64 | 113.49 / 115.23 | 104.23 / 110.33 | 111.15 / 143.75 |
| p2p-Gnutella31 | 128 | 1 × 64 | 233.30 / 241.60 | 168.70 / 177.83 | 176.81 / 190.50 |
| cage12 | 64 | 2 × 64 | 692.74 / 703.33 | 496.21 / 504.95 | 702.76 / 722.56 |
| cage12 | 128 | 2 × 64 | 1182.42 / 1194.79 | 835.97 / 848.52 | 1110.49 / 1139.14 |

Against the measured active SpMM pipeline, the selected Graph candidates improved latency by 4.6–6.2% on Gnutella and 24.7–29.4% on cage12. At cage12 width 128, the one- and two-warp V64 Graph results were within 0.2%. The CLI sweep supports widths up to 128 and compares configurations for which the untiled attention path can also fuse. All paths leave the default selection unchanged.

All timed paths passed the FP64 accumulation reference using FP32 probabilities, with maximum absolute error 9.54e-7. Replay checks included an odd value width, an all-empty mask, a wide mask that uses tiling to stay fused, and one that requires the fallback.

Nsight Systems captured 32 calls per path and confirmed one kernel per call. Gnutella width 64 kernel medians were 114.38 µs default and 102.35 µs selected. Cage12 width 128 medians were 1191.26 and 843.12 µs. The selected kernels used 32 and 64 threads per CTA respectively, and the default used 128. These traces establish launch geometry and duration. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  for matrix in p2p-Gnutella31.txt.gz cage12.tar.gz; do
    for width in 64 128; do
      python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-tile-sweep --value-width "$width" \
        --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
        --out "results/local/sddmm-attention-tiles/$matrix-v$width-$phase"
    done
  done
done
```
