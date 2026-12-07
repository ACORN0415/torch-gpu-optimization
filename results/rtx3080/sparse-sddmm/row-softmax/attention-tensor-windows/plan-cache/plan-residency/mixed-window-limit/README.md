# Mixing small Tensor Core windows with the CSR remainder

[한국어](README.ko.md)

The coverage experiment found that mixing 128-key Tensor Core windows with sparse CSR rows could raise the resource requirements for every CTA in the grid. We added the optional `mixed_key_tile_limit` argument to `sampled_csr_attention_hybrid`. With `single_launch=True` and a limit of 32 or 64, eligible smaller windows share a grid with the CSR remainder, and larger groups run in the existing standalone Tensor Core kernels. Both parts write disjoint rows in the same caller output. The path uses the original plan and existing window offsets. If every window exceeds the limit, dispatch uses the split path.

## RTX 3080 results

The experiment compared online CSR, full mixed, fully split, mixed limited to 32 or 64 keys, and rebuilding the CPU plan with a maximum key tile of 32 or 64. Caps without any Tensor Core windows were omitted. Each configuration used the same BF16 Q/K width 33, BF16 V width 67, FP32 output, four SIMT warps and online schedule. All plans and output buffers were already resident. Three seeds each measured nine shuffled rounds of two replays of separate 32-call CUDA Graphs. Eager and replay outputs matched CSR over all rows, with sampled rows additionally checked against FP64. Pitched Q/K/V tests covered caller output, online and whole-row schedules, heavy CTA interleaving, empty rows and invalid arguments.

Values below are paired median latency savings of the 64-key mixed limit. Positive values are faster. The six synthetic masks have 8,192 rows, 16 edges per row and 50% Tensor Core edge coverage. The larger key pool occupies 1, 4 or 7 of the eight eligible windows in each group of 16. The other eligible windows use the named smaller pool.

| Input | Median latency | vs CSR | vs full mixed | vs fully split |
|---|---:|---:|---:|---:|
| 32-key pool, 1 large window | 62.18 µs | 22.40% | 11.42% | 3.70% |
| 32-key pool, 4 large windows | 70.30 µs | 22.72% | 16.15% | 5.04% |
| 32-key pool, 7 large windows | 69.39 µs | 20.09% | 11.11% | 4.51% |
| 64-key pool, 1 large window | 64.14 µs | 20.62% | 11.91% | 6.96% |
| 64-key pool, 4 large windows | 62.82 µs | 22.20% | 17.37% | 7.01% |
| 64-key pool, 7 large windows | 69.73 µs | 18.56% | 10.33% | 16.44% |
| bcsstk16 | 123.74 µs | 29.40% | −1.73% | 3.58% |
| bcsstk17 | 107.90 µs | 68.65% | 2.78% | 4.77% |
| bcsstk18 | 78.38 µs | 48.35% | −0.45% | 1.39% |

For ca-AstroPh, cage12 and wiki-Vote, the 128-key plan contained only 128-key windows, so this option dispatched the split path. Rebuilding with a 64-key cap shunted most Tensor Core edges to CSR on the three structural matrices. On bcsstk17 it kept 9,251 of 351,436 window edges and ran at 338.83 µs. The launch-only limit kept all 351,436 window edges and ran at 107.90 µs. On synthetic masks with only one large window per group, rebuilding with a 64-key cap was faster than limiting fusion to the existing plan. Plan construction and upload costs were excluded. These results establish a distinct opt-in execution path on SM86. They do not justify an automatic limit.

In the 64-key pool mask with four large windows, Nsight showed that full mixing launched 1,280 CTAs per call at 226 registers per thread and 40 KiB shared memory per CTA. The 64-key mixed limit used 168 registers and 20 KiB for the 1,152 mixed CTAs. The 128 standalone window CTAs retained the full resource requirements. A capped plan used the smaller resource footprint but launched 1,664 mixed CTAs after returning the large windows to CSR.

## Reproduction

Set `experiment` to this directory, `fixtures` to a generated fixture directory and the bash array `matrices` to the six real input archives. Check their names and hashes in [fixtures.sha256](fixtures.sha256). Run from the repository root.

```bash
python "$experiment/make_fixtures.py" "$fixtures"
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/../resident-probe/bench.py" \
  --steady-only --compare-key-tiles --matrices "$fixtures"/two-pools-*.txt.gz "${matrices[@]}" \
  --out "$experiment/timings.csv"
python "$experiment/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
```

Profile one fixture and seed with `--compare-key-tiles --profile MODE` and the Nsight Systems `cudaProfilerApi` capture range and CUDA Graph node tracing. Timing, correctness checks and profiling used the shared lock and verified that no CUDA compute process was listed before each group of runs. Windows telemetry was not continuously sampled.

[Raw timings](timings.csv) · [Paired results](summary.csv) · [Nsight launches](nsys-kernels.csv) · [Pitched correctness](pitch-check.txt) · [GPU telemetry](telemetry.csv)
