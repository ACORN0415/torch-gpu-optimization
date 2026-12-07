# Warp count for partial fusion of Tensor Core windows

[한국어](README.ko.md)

This experiment compares two and four warps on the RTX 3080 across packed CSR, full mixed attention, split attention and mixed attention limited to 64-key windows. The 64-key limit uses the same plan as full mixed and launches 128-key windows separately. Standalone Tensor Core window kernels use four warps in both settings. The warp-count change applies to CSR and mixed kernels.

All candidates shared input data, one FP32 output buffer and resident metadata. Q and K had BF16 width 33. BF16 V widths were 32 and 67. The same three seeds each used nine shuffled timing rounds with two replays of separate 32-call CUDA Graphs per round. Full results matched the CSR baseline in eager and graph replay, and sampled rows matched FP64. The suite covers five real masks and four controlled masks with equal row degrees and 50% Tensor Core edge coverage.

## Results

| Input | V width | Full mixed 2 warps | Full mixed 4 warps | Limited mixed 2 warps | Limited mixed 4 warps |
|---|---:|---:|---:|---:|---:|
| Synthetic 64/128-key pools, 4 large windows | 32 | 32.51 µs | 37.46 µs | 36.66 µs | 40.80 µs |
| Synthetic 64/128-key pools, 4 large windows | 67 | 82.50 µs | 76.24 µs | 53.20 µs | 63.33 µs |
| bcsstk16 | 32 | 64.98 µs | 73.07 µs | 59.52 µs | 75.07 µs |
| bcsstk16 | 67 | 211.60 µs | 121.01 µs | 113.06 µs | 122.94 µs |
| bcsstk17 | 67 | 244.05 µs | 110.35 µs | 118.58 µs | 108.30 µs |
| bcsstk18 | 67 | 216.72 µs | 78.05 µs | 106.38 µs | 79.76 µs |

Values are per-configuration medians across three seeds. In the synthetic input above, either warp count favored full mixed at V=32 and limited mixed at V=67. In bcsstk16, limiting to 64 keys at V=67 lowered the 2-warp latency by 46.55% compared with full mixed at two warps, and by 6.57% compared with full mixed at four warps. Four warps still led at V=67 on the other structural matrices.

Across the four synthetic masks, full mixed at two warps was fastest for all 12 seeds and masks at V=32. At V=67, the 64-key limit at two warps won eight of those 12 trials. Split at two warps and CSR at two warps each won two. The five real matrices had different winners at V=67. In particular, cage12 favored four-warp online CSR (1.90 ms versus 7.44 ms at two warps). No single warp count or mixed key limit is supported across these cases. These measurements excluded initial compilation, plan preparation, and upload.

In the representative synthetic trace, full mixed at two warps used 167 registers per thread and 16 KiB shared memory per CTA at V=32. At V=67 it used 255 registers and 40 KiB. At V=67 the limited mixed 2-warp kernel used 255 registers and 20 KiB on both the synthetic mask and bcsstk16. Separate 128-key windows used 40 KiB. These are launch resources. The traces did not measure achieved occupancy.

## Reproduction

Set `experiment` to this directory and `matrices` to a bash array with the nine [input archives](fixtures.sha256). Synthetic inputs can be regenerated with [the previous fixture generator](../mixed-window-limit/make_fixtures.py). Run from the repository root.

```bash
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/../resident-probe/bench.py" \
  --steady-only --paired-warps --value-widths 32 67 --matrices "${matrices[@]}" \
  --out "$experiment/timings.csv"
python "$experiment/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
```

To profile, pass one fixture, one seed, one value width and a name such as `--profile hybrid-mixed-w2`. Use Nsight Systems with the `cudaProfilerApi` capture range and CUDA Graph node tracing. GPU timing and profiling ran under the shared lock with no listed CUDA compute processes at startup. Windows telemetry was not continuously sampled.

[Raw timings](timings.csv) · [Paired results](summary.csv) · [Nsight launches](nsys-kernels.csv) · [GPU telemetry](telemetry.csv)
