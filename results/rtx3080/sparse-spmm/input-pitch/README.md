# Aligned dense input row strides in hybrid SpMM

The Tensor Core and residual branches accept a dense input with contiguous columns and a padded row stride. Both use the physical row stride to read inputs and the logical width for channel masks. Output remains contiguous. For logical width 67, the two candidate inputs have row strides 80 and 96, in elements. A separate candidate allocates and copies the stride-80 input on every call.

RTX 3080, FP16 operands and FP32 output. Matches share the same compact row plan, output tile, warp count, input values and output shape. Each timing batch averages 12 calls. Graph and synchronized eager medians pool three processes. The reused-input timings exclude the padding copy. The copy-inclusive Graph measures the GPU copy and SpMM, with allocation performed during capture. The copy-only sidecars use events around 12 calls and include issuer gaps.

Each latency cell is Graph / eager in µs for four warps and a 32-column output tile. Medians pool 198 timing batches per method and clock. The width-128 row is an already-aligned control whose stride remains 128 in all cases.

| Mask and width | Contiguous | Reused, align 16 | Reused, align 32 | Align 16, copy each call |
| --- | ---: | ---: | ---: | ---: |
| bcsstk17, 67 | 36.31 / 76.57 | 33.74 / 76.03 | 32.85 / 76.56 | 39.68 / 116.86 |
| ca-HepTh, 67 | 106.92 / 115.78 | 109.31 / 118.03 | 109.26 / 117.67 | 141.99 / 155.87 |
| bcsstk17, 128 | 36.27 / 76.98 | 36.52 / 76.58 | 36.44 / 76.66 | 45.82 / 125.15 |

On bcsstk17 width 67, reused strides 80 and 96 cut the matched Graph median by 7.1% and 9.5%, respectively. Stride 80 won against contiguous in every process. Using only the reused pitched input, its backing increased from 1,470,516 bytes to 1,755,840 bytes at stride 80 or 2,107,008 bytes at stride 96. If the original tensor is also retained, the entire pitched allocation is additional. The output allocation is unchanged. Copying per call lost its Graph advantage and added substantial eager overhead. On ca-HepTh, the best hybrid channel-tile configuration still used contiguous input, and the grouped FP32 CSR control led overall at 62.55 µs Graph.

Nsight Systems captured 32 bcsstk17 width-67 Graph replays per path. Kernel medians were 37.99 µs contiguous, 34.85 µs at reused stride 80 and 33.70 µs at reused stride 96. The copy-inclusive path added a conversion kernel with median 6.75 µs. [Kernel summaries](profile/)

All methods matched the PyTorch CSR reference with a maximum absolute error of 1.53e-5. Replay checks with FP16/BF16 used shifted, padded input views with NaN in inactive channels, width 67, mixed tiled/residual/empty rows, and fused and split schedules.

```sh
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 67' 'ca-HepTh.txt.gz 67' 'bcsstk17.tar.gz 128'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --pitch-sweep --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-pitch/$matrix-v$width-$phase"
  done
done
```
