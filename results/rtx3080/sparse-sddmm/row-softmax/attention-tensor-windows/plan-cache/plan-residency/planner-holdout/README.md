# Calibrated CSR attention planner on a held-out timing phase

[한국어](README.ko.md)

The cost selector accepts calibrated candidates from the caller and minimizes setup time plus the number of calls times per-call latency. An optional budget filters persistent GPU allocations. This budget does not cap transient workspace or inputs and outputs. The selector returns a candidate without launching or tuning a kernel.

We calibrated each mask separately using phases 1–3 from the [residency experiment](../README.md). Setup is the median across observations. The amortized per-call estimate is the median batch time divided by calls for batches of 64, 256 and 1,024. Retained memory uses the maximum measured allocation for each candidate. The fourth phase repeats the same masks and batch sizes in independent processes. It is a test of timing generalization on the same RTX 3080 and masks, with no claims about unseen graphs or hardware.

The scenarios charge both CSR and hybrid candidates for one-time plan preparation, charge the same costs under a 512 KiB persistent budget, or exclude preparation for candidates whose metadata is hypothetically already resident. The oracle is the fastest feasible single phase-4 measurement at the same call count. The loss is 100 × (chosen latency / oracle latency − 1).

| Scenario | Conditions | Exact oracle matches | Median loss | Worst loss |
|---|---:|---:|---:|---:|
| First batch | 15 | 5 | 0.47% | 23.67% |
| First batch, 512 KiB budget | 15 | 9 | 0.00% | 10.77% |
| Already resident | 15 | 10 | 0.00% | 28.38% |

For bcsstk17 at 64 calls, first-batch calibration selected packed upload from the CPU cache. Its observed total time was 58.03% below the fastest CSR baseline. With plans already resident, it selected resident hybrid, 62.52% below the fastest CSR baseline. For cage12 at one call, first-batch selection missed by 23.67%, and resident selection by 28.38%. The startup effects of single calls are poorly captured by the long-batch per-call estimate, and the phase-4 oracle is itself a single noisy measurement. This selector is explicit and is not wired into the hybrid attention default.

Phase 4 ran under the shared RTX 3080 lock and repeated the benchmark's packed-reference output checks. Windows telemetry was not collected continuously. No profiler was run in the holdout phase.

[Predictions and held-out outcomes](predictions.csv)

Reproduce the fourth phase using [the residency benchmark](../../bench.py) with the previous options and `--phase 4`. Then run `PYTHONPATH=src python <plan-residency>/evaluate_planner.py <plan-residency> <planner-holdout> predictions.csv` from the repository root.
