# Independent output tiles for prepared MLP on RTX 3080

`prepare_mlp(..., up_tile_n=32, down_tile_n=32)` now allows the two output tiles to be selected independently. The sweep tests all nine combinations from 16, 32 and 64 columns per projection. K depth stays 64, the row tile stays 16, and the residual and GELU remain fused into their respective projections. Each candidate retains one hidden buffer and one result buffer between calls.

Three processes contributed 84 samples per cell. CUDA Graph uses GPU events, and eager uses synchronized wall time. Medians are in µs. For each cell the winning tile pair is selected from the same sweep used for reporting. Full results include every tile and PyTorch control.

| Dtype | M × D × H × N | Clock | Default 32 / 32 | Best tile up / down | Best time |
|---|---|---|---:|---|---:|
| bfloat16 | 1 × 2048 × 4096 × 2048 | eager-wall | 64.53 | 32 / 32 | 64.53 |
| bfloat16 | 1 × 2048 × 4096 × 2048 | graph-gpu | 55.85 | 32 / 32 | 55.85 |
| bfloat16 | 3 × 127 × 65 × 79 | eager-wall | 50.91 | 64 / 32 | 49.14 |
| bfloat16 | 3 × 127 × 65 × 79 | graph-gpu | 11.26 | 16 / 16 | 10.03 |
| bfloat16 | 16 × 2048 × 4096 × 2048 | eager-wall | 65.28 | 32 / 32 | 65.28 |
| bfloat16 | 16 × 2048 × 4096 × 2048 | graph-gpu | 56.31 | 32 / 32 | 56.31 |
| bfloat16 | 16 × 4096 × 2048 × 4096 | eager-wall | 66.30 | 32 / 32 | 66.30 |
| bfloat16 | 16 × 4096 × 2048 × 4096 | graph-gpu | 57.26 | 16 / 32 | 57.25 |
| float16 | 1 × 2048 × 4096 × 2048 | eager-wall | 66.63 | 16 / 16 | 66.02 |
| float16 | 1 × 2048 × 4096 × 2048 | graph-gpu | 57.09 | 32 / 16 | 56.95 |
| float16 | 3 × 127 × 65 × 79 | eager-wall | 49.45 | 32 / 16 | 47.97 |
| float16 | 3 × 127 × 65 × 79 | graph-gpu | 11.09 | 64 / 32 | 10.11 |
| float16 | 16 × 2048 × 4096 × 2048 | eager-wall | 67.28 | 64 / 16 | 66.81 |
| float16 | 16 × 2048 × 4096 × 2048 | graph-gpu | 57.69 | 16 / 16 | 57.39 |
| float16 | 16 × 4096 × 2048 × 4096 | eager-wall | 66.28 | 32 / 64 | 66.00 |
| float16 | 16 × 4096 × 2048 × 4096 | graph-gpu | 56.23 | 32 / 32 | 56.23 |

The best improvements for the three larger shapes were below 1%. The odd M=3, D=127, H=65, N=79 shape improved by 8.8% in FP16 and 11.0% in BF16 Graph replay. The tile choices for eager and Graph differ for this shape. The default stays 32 / 32. All candidates passed against the FP64 reference with rounding at the existing linear, GELU and residual boundaries.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.prepared_mlp_bench --residual --tile-sweep --phase "$phase" \
    --out "results/local/prepared-mlp-tiles/run-$phase"
done
```

The separate phase-11 holdout kept the tile choices made on phases 1–3. On the odd shape, FP16 64 / 32 reduced Graph latency from 10.37 to 10.20 µs (1.7%), and BF16 16 / 16 increased latency from 9.69 to 9.90 µs (2.2%). The larger gains from the selection sweep did not reproduce in this fresh process.

[Nsight Systems](profile/) used the same odd shape and phase 11 with 32 eager calls per candidate. Both tile pairs launched two GEMM kernels per call. Across the two projections together, the FP16 median per-kernel duration increased from 2.62 to 3.25 µs, while the BF16 median stayed at 2.62 µs. These kernel medians and the Graph timings cover different dispatch modes. The profiling follow-up only added shape and dtype selection.
