# Specialized final output tiles in hybrid SpMM

The last partial column block can use its own power-of-two tile, with a minimum of 16 columns. All preceding blocks use the configured full tile. Tensor Core, residual CSR and empty-row CTAs translate the final channel index to the same logical start. This keeps the launch grid, fixed-mask plan, memory layout and output allocation unchanged. Widths whose remainder does not fit a smaller tile use the uniform path.

RTX 3080, contiguous FP16 inputs and FP32 outputs. Warm Graph event and synchronized eager timings pool 180 batches per method and clock from three processes with 12 calls per batch. Matched comparisons hold the main tile, warp count and input plan fixed.

| Input | Warps | Uniform tile → last tile | Matched Graph, uniform → specialized | Matched eager, uniform → specialized |
| --- | ---: | ---: | ---: | ---: |
| bcsstk17, width 67 | 4 | 64 → 16 | 40.83 → 31.83 µs | 78.49 → 78.65 µs |
| bcsstk17, width 137 | 2 | 128 → 16 | 67.33 → 48.64 µs | 78.77 → 80.88 µs |
| ca-HepTh, width 67 | 4 | 64 → 16 | 87.47 → 84.91 µs | 96.07 → 94.12 µs |

The best bcsstk17 specialized schedules reduced Graph latency 22.0% and 27.8% from their matched uniform controls. Against the best uniform, single-launch compact schedule, the reductions were 13.7% from 36.86 µs and 17.0% from 58.62 µs. The best overall eager candidates remained uniform. On ca-HepTh, the 128-column tile has an effective no-op tail option at width 67 and the fastest overall route remained grouped FP32 CSR at 62.64 µs Graph.

Nsight Systems captured 32 Graph replays per path. Each configuration used one kernel per call. For bcsstk17, matched kernel medians were 42.77 → 31.92 µs at width 67 and 69.25 → 49.32 µs at width 137. [Kernel summaries](profile/)

The largest absolute error against PyTorch CSR was 1.91e-5. FP16/BF16 Graph replay covered a shifted pitched input of width 155, with two full 64-column blocks and one 32-column block, plus nonempty and empty rows and both launch modes. The check changed inputs and poisoned the output before replay.

```sh
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 67' 'bcsstk17.tar.gz 137' 'ca-HepTh.txt.gz 67'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --tail-sweep --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-small-tail/$matrix-v$width-$phase"
  done
done
```
