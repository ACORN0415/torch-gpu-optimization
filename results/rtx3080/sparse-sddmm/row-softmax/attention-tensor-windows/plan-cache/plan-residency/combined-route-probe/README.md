# One-graph calibration of CSR attention candidates

[한국어](README.ko.md)

The previous calibration captured one short CUDA Graph per route. This experiment captures all eight routes in a single graph and uses external CUDA events to bracket each route. Each route has four calls per replay. The two methods each evaluate six replays per route. Separate captures use three shuffled timing rounds of two replays. The combined capture shuffles the route order once per seed and replays that fixed order six times, synchronizing on the last recorded event and reading all intervals after each replay. The probe wall clock includes capture, replay, synchronization, reading the measurements and selection. Candidate preparation and eager warm-up precede both probes. Probe order varies across seeds.

## Results on RTX 3080

Six real CSR masks cover 36 mask, V-width and seed combinations. All paths use the same warmed kernels, resident plans, BF16 Q/K width 33 and V width 32 or 67, and FP32 output. Calibration choices are tested against separate 32-call CUDA Graphs over modified Q and V, with nine shuffled rounds per seed. All rows matched the CSR baseline before and after replay. Sampled rows, including high-degree rows, matched FP64.

| Probe | Median wall cost | Max wall cost | Exact fastest choice | Within 5% of fastest | Max latency gap | Net gain at 1,024 calls |
|---|---:|---:|---:|---:|---:|---:|
| Separate graphs | 20.42 ms | 141.14 ms | 20/36 | 29/36 | 68.64% | 4.85% median, 20/36 positive |
| One combined graph | 18.20 ms | 214.87 ms | 19/36 | 31/36 | 25.35% | 7.92% median, 21/36 positive |

The combined approach saved wall time in 24 of 36 trials. The median paired saving was 4.18%. On bcsstk14 at V=32, the largest separate-probe miss chose limited mixed at 10.50 µs instead of full mixed at 6.22 µs. The largest combined-probe miss was wiki-Vote at V=67, choosing 173.73 µs CSR while the long replay's optimum was 138.59 µs. That trial also had the highest combined wall cost. Neither method had a positive net saving versus four-warp CSR at 64 or 256 calls after charging wall cost. There was no universal break-even. The analysis excludes cold kernel compilation and initial plan setup.

Nsight confirmed one combined graph launch, sixteen timestamp records, and a single host event wait in both representative captures. bcsstk14 recorded 56 kernel nodes and wiki-Vote 48, for the same 32 high-level attention calls. Some hybrid paths launch more than one kernel. The profiler capture performs one replay to inspect the graph rather than running the full calibration.

## Reproduction

Set `experiment` to this directory and `matrices` to a bash array of the six [input archives](fixtures.sha256). The earlier [structure evaluation](../structural-route/README.md) lists SuiteSparse sources. Run from the repository root.

```bash
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/../resident-probe/bench.py" \
  --compare-probes --paired-warps --value-widths 32 67 --matrices "${matrices[@]}" \
  --out "$experiment/timings.csv"
python "$experiment/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
```

For Nsight Systems, use one matrix, one width and one seed with `--paired-warps --profile combined-probe`; enable CUDA Graph node tracing and the `cudaProfilerApi` capture range. All GPU timings and profiles checked for active CUDA compute processes and ran under the shared lock. Windows telemetry was not continuously sampled. Dispatch remains an explicit choice by the caller.

[Raw timings](timings.csv) · [Per-seed decisions and costs](summary.csv) · [Nsight graph counts](nsys-graph.csv) · [GPU telemetry](telemetry.csv)
