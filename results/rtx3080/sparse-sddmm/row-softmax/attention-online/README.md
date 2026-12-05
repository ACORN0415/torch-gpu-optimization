# Online softmax for high-degree CSR attention

For degree bands larger than the selected edge tile, one CTA streams the row. It keeps a running maximum, denominator and normalized FP32 output. Each new tile rescales the old output and normalizes its contributions before multiplying by V, avoiding overflow from large representable values. The high-degree branch holds the full V output width in one accumulator. Shorter bands retain the ordinary path with 16-column V tiles and up to four rows per CTA. Empty-row initialization shares the launch.

RTX 3080, BF16 Q/K and FP32 V, all widths 64. The online sweep varies the edge tile (32, 64, 128) and QK feature tile (16, 32). Each CUDA Graph event or synchronized eager batch averages 12 calls. The reported medians pool three processes. CSR, inputs and plans are shared across candidates. Compilation and preparation are excluded from the latency samples.

Each latency cell is Graph / eager in µs. The selected configuration within each family has the lowest pooled Graph median. Eager timings are for the same selected configuration.

| Mask | Edge tile / QK tile | Online rows | Online | Best prior Graph schedule |
| --- | ---: | ---: | ---: | ---: |
| Wiki-Vote | 64 / 32 | 420 | 50.18 / 103.38 | 64.25 / 106.90 (whole-row QK16) |
| email-Eu-core | 64 / 32 | 101 | 17.45 / 96.42 | 18.90 / 97.85 (whole-row QK32) |
| Gnutella | 32 / 16 | 50 | 95.06 / 105.35 | 86.19 / 99.15 (four packed rows, two warps) |

The latency changes compare full schedules, including the high-degree V accumulator and the packing cutoff. Wiki-Vote's first process had much higher Graph times across methods. Online beat the prior whole-row method in all three processes. In email, the selected online configuration led Graph in all three, while the ungrouped four-warp full-width kernel remained fastest in eager at 84.65 µs. The 128-edge setting has no online rows in Gnutella and is excluded there.

Three additional Wiki-Vote processes with kernels already cached all selected the 64-edge, QK32 configuration. Pooled Graph medians were 50.21 µs online, 63.91 µs for the best whole-row QK control, and 77.57 µs for probabilities plus natural SpMM. Pooled eager medians were 103.49, 105.85 and 209.94 µs, respectively, using the fastest candidate in each family for that clock.

All output checks passed against FP64 accumulation with FP32 probabilities, with maximum absolute error 7.16e-7. Separate replay checks cover mixed and long rows, tails, odd features and value widths, and an input with finite V values of 2e38. Incremental PyTorch tensor allocation on Wiki-Vote was the same for the whole-row and online fusion paths (2,124,288 bytes), versus 2,539,520 bytes for the materialized pipeline.

Nsight Systems traced 32 Graph replays per path. Each used one kernel with the same CTA count within its fixture. On Wiki-Vote, the kernel median fell from 62.09 to 48.40 µs, and registers per thread fell from 168 to 96. On email, the kernel median fell from 13.89 to 12.82 µs and registers fell from 128 to 96. [Traces and launch geometry](profile/)

```sh
for phase in 1 2 3; do
  for matrix in wiki-Vote.txt.gz email-Eu-core.txt.gz p2p-Gnutella31.txt.gz; do
    flags=()
    if [[ "$matrix" != wiki-Vote.txt.gz ]]; then
      flags+=(--attention-pack-sweep --attention-split-sweep)
    fi
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-online-sweep "${flags[@]}" \
      --matrix "results/local/spmm-matrices/$matrix" --phase "$phase" \
      --out "results/local/sddmm-attention-online/$matrix-$phase"
  done
done
```

To reproduce the Wiki-Vote confirmation runs, use the same command with Wiki-Vote alone and phases 4, 5 and 6.
