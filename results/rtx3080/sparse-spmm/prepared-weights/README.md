# Prepared weights for fixed-value Tensor Core SpMM

The preparation kernel writes a contiguous FP16/BF16 value tile for each Tensor Core row group. The execution kernel loads those tiles directly. The SIMT residual still reads the original CSR values. Rebuild the prepared plan whenever CSR values change. The byte-map path supports changing values without preparing a new tile.

RTX 3080, FP16 values and features, FP32 accumulation and output. Matched comparisons keep input tensors, clustering, warp count and output contract fixed. The two-warp option also applies to the byte-map path. Each Graph event and synchronized eager batch averages 12 calls. Medians pool 66 batches per method and clock across three processes. Preparation is timed separately using an event around 12 warm packing calls, including launch and allocation gaps.

Graph medians in µs.

| Mask | Width | Byte map, 4 warps | Prepared, 4 warps | Byte map, 2 warps | Prepared, 2 warps |
| --- | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 64 | 22.32 | 22.87 | 21.16 | 20.86 |
| bcsstk17 | 128 | 30.42 | 31.49 | 30.81 | 30.72 |
| ca-GrQc | 64 | 62.46 | 62.72 | 56.83 | 57.26 |

For bcsstk17 width 64, the pooled two-warp median favored preparation while each of the three per-process paired medians favored the byte map. The two-warp byte map improved the pooled Graph median by 5.2% over the four-warp byte map. At width 128 the four-warp byte map had the lowest median. At ca-GrQc, the FP32 two-warp CSR control led overall at 29.87 µs Graph. The four-warp prepared bcsstk17 path at width 64 reached 65.39 µs eager versus 66.51 µs for the matched byte map and 65.06 µs for the fastest eager control.

The logical bcsstk17 execution plan grew from 1,894,876 to 3,332,572 bytes. Retaining the byte map for future repacking also retains its index buffer. The warm preparation medians were 72.70 and 122.96 µs in the width-64 and width-128 benchmark processes, respectively. The preparation kernel itself is independent of output width.

Nsight Systems traced 32 Graph replays on bcsstk17 width 64. Execution took one kernel per path. Kernel medians were 17.44 µs for the two-warp byte map, 17.70 µs for two-warp prepared weights, and 17.95 µs for the four-warp byte map. [Kernel summaries](profile/)

Maximum absolute error against PyTorch CSR was 1.53e-5 across all methods. FP16/BF16 checks verified exact packing from both map encodings, empty packing plans, odd-width Graph replay with changed dense inputs, and rebuilding after changing CSR values.

```sh
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 64' 'bcsstk17.tar.gz 128' 'ca-GrQc.txt.gz 64'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-prepared/$matrix-v$width-$phase"
  done
done
```
