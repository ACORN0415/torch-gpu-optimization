# Eager CUDA event probes for CSR attention route selection

[한국어](README.ko.md)

The previous calibration compared one CUDA Graph per candidate with a combined graph. This experiment adds a capture-free probe. Each eager round shuffles the candidate order and records CUDA events around two calls per candidate. One synchronization at the end covers all three rounds. This uses six calls per route, compared with 24 calls per route in the graph probes. We compare the cost of each full selection method, including host dispatch, rather than normalize away the number of calls. The same workloads and already-warmed kernels are used for each method. The order of the three probes rotates by seed.

## RTX 3080 results

Resident plans, BF16 Q/K width 33 and V width 32 or 67, and the same caller FP32 output were used. Six masks include Tensor Core windows and ca-GrQc has no windows. Independent evaluation uses nine shuffled measurements of two 32-call Graph replays per candidate on changed Q and V. Whole outputs match CSR before and after replay, and sampled rows match FP64.

| Probe | Median wall cost | Max wall cost | Exact fastest | Within 5% of fastest | Max latency gap | 256-call net gain | 1,024-call net gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Separate graphs | 17.63 ms | 144.50 ms | 29/42 | 38/42 | 33.58% | 0/42 positive | −10.76% median, 16/42 positive |
| Combined graph | 14.79 ms | 138.99 ms | 30/42 | 40/42 | 6.64% | 0/42 positive | −7.35% median, 19/42 positive |
| Eager | 9.04 ms | 33.74 ms | 20/42 | 27/42 | 340.46% | 1/42 positive | 0.76% median, 22/42 positive |

The eager probe reduced wall cost by a paired median 53.96% versus separate captures and 53.72% versus the combined graph. Its worst mismatch occurred on bcsstk14, V=32, seed 83. It chose four-warp CSR at 27.34 µs in long replay, while full mixed with two warps took 6.21 µs. No method had a positive net saving versus four-warp CSR at 64 calls. The net calculation charges measured probe wall cost once and assumes the chosen route is reused without changing tensors or the plan shape. It excludes cold compilation and plan preparation.

In separate Nsight traces, eager probing launched 84 kernels on bcsstk14 and 72 on wiki-Vote, with 48 CUDA event records and one host wait in each trace. The median gap between consecutive kernels was 97.70 µs on bcsstk14 and 2.37 µs on wiki-Vote. These gaps can contain CPU submission delay and event bookkeeping. The traces show idle intervals rather than attributing the measured route error to a specific cause. The experiment remains an opt-in benchmark.

## Reproduction

From the repository root set `experiment` to this directory and `matrices` to the seven [input archives](fixtures.sha256). The [structure evaluation](../structural-route/README.md) lists the public dataset sources.

```bash
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/../resident-probe/bench.py" \
  --compare-probes --compare-eager --paired-warps --value-widths 32 67 \
  --matrices "${matrices[@]}" --out "$experiment/timings.csv"
python "$experiment/../combined-route-probe/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
```

To profile, pass one fixture, width and seed with `--paired-warps --profile eager-probe` and use the Nsight Systems `cudaProfilerApi` capture range. All GPU timings and profiles ran under the shared lock after checking the compute process list. Windows telemetry was not continuously sampled.

[Raw timings](timings.csv) · [Per-seed decisions](summary.csv) · [Nsight eager launches](nsys-eager.csv) · [GPU telemetry](telemetry.csv)
