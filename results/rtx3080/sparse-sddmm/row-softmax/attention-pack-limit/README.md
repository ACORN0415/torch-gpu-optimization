# Maximum row degree for single-launch CSR attention packing

The requested limit can be 4, 8, 16, 32 or 64. A band packs only if its padded degree, rows per CTA and the larger of the feature and V tiles fit the 32,768-element limit. The launcher and the kernel use the same effective cutoff. Larger bands still run in the same kernel with one row per CTA. The default cutoff is 16 for callers that opt into packing.

RTX 3080, BF16 Q/K and FP32 V, all widths 64. Both configuration families pack four rows per CTA. The first uses two warps and V tile 64. The second uses four warps and V tile 16. The comparison uses matching fixed masks, features and reusable row plans. Warm Graph event and synchronized eager timings each pool 84 batches across three processes, each batch averaging 12 calls. Compilation and plan preparation are excluded.

Graph medians in µs by maximum packed degree. Values on each row vary only the degree limit.

| Mask | Warps × V tile | 4 | 8 | 16 | 32 | 64 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gnutella | 2 × 64 | 98.47 | 98.30 | **86.61** | 87.76 | 93.61 |
| Gnutella | 4 × 16 | 121.86 | 120.53 | 94.21 | 99.16 | 120.74 |
| cage12 | 2 × 64 | 500.27 | 495.49 | 468.39 | **464.43** | 628.10 |
| cage12 | 4 × 16 | 1035.90 | 1006.63 | 948.05 | 926.93 | 1032.14 |
| email-Eu-core | 2 × 64 | 33.96 | 32.94 | 33.58 | 33.02 | 33.19 |
| email-Eu-core | 4 × 16 | **21.97** | 22.19 | **21.97** | 22.53 | 22.53 |

On cage12, extending the two-warp V64 configuration from degree 16 to 32 improved Graph latency 0.8% and eager latency 0.9% (480.97 → 476.59 µs). Extending to degree 64 made Graph 35.2% slower than degree 32, even though it saved 36 additional CTAs. Gnutella kept the previous degree-16 configuration, with 86.61 µs Graph and 99.05 µs eager. On email, degree 4 and 16 were effectively tied in the four-warp V16 configuration, while the two-launch degree split ran at 20.39 µs Graph. The one-row baseline with fused empty fill led email eager at 82.49 µs.

| Mask | CTA count at 4 | At 8 | At 16 | At 32 | At 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gnutella | 17,742 | 17,373 | 7,154 | 7,025 | 6,989 |
| cage12 | 130,228 | 123,652 | 71,965 | 32,593 | 32,557 |
| email-Eu-core | 735 | 687 | 589 | 433 | 303 |

The grid counts include fill CTAs and apply to the two measured four-row configurations. Cage12 has no band eligible at degree 4, so that request uses the one-row kernel. All timed outputs passed against FP64 accumulation with FP32 probabilities. Maximum absolute error was 7.16e-7. Separate checks cover Graph replay with partial groups through degree 64, and a feature width of 256 that clamps the requested limit from 64 to 32.

Nsight Systems captured one kernel per replay in all five traces, with 32 replays each. Cage12 at cutoff 32 used 116 registers per thread and took 463.08 µs median. At cutoff 64 it used 255 registers per thread and took 631.02 µs with nearly the same grid size. On Gnutella, the cutoff 16 to 64 change raised register use from 128 to 255 and traced kernel time from 84.87 to 94.19 µs. [Launch geometry and traces](profile/)

```sh
for phase in 1 2 3; do
  for matrix in p2p-Gnutella31.txt.gz cage12.tar.gz email-Eu-core.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-pack-limit-sweep --attention-split-sweep \
      --attention-tile-sweep --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/sddmm-attention-pack-limit/$matrix-$phase"
  done
done
```
