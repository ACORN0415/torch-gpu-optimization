# Preparing a calibrated CSR attention route once

[한국어](README.ko.md)

`prepare_attention_execution` connects the existing cost selector to actual dispatch. It filters candidates by estimated persistent plan bytes and minimizes setup plus expected calls times calibrated latency. Only the selected factory runs. Its returned callable owns or references the prepared plan and is invoked directly on later calls, including within CUDA Graph capture. Candidates are supplied by the caller. Calibration must match the workload, tensor layout, device and timing mode. Plan data must remain valid while the callable is in use.

```python
from torch_gpu_optimization.sparse.attention.sparse_attention_execution_planner import (
    AttentionExecutionCandidate,
    AttentionExecutionCost,
    prepare_attention_execution,
)

candidates = (
    AttentionExecutionCandidate(AttentionExecutionCost("csr", 40, 18, 32_768), prepare_csr),
    AttentionExecutionCandidate(AttentionExecutionCost("mixed", 550, 8, 65_536), prepare_mixed),
)
prepared = prepare_attention_execution(candidates, expected_reuse=256, max_resident_bytes=65_536)
prepared.run(q, k, v, out=out)
```

Here `prepare_csr` and `prepare_mixed` are caller factories returning the corresponding bound plan launchers. The example costs are illustrative. The budget filters the supplied cost estimates.

## Benchmark design

Eight CSR and hybrid candidates used an RTX 3080, compact BF16 Q/K width 33 and V width 67, and FP32 output. Earlier measurements from the same three masks supply the per-call calibration. This experiment uses three new seeds and measures fresh CPU metadata creation and GPU upload. It independently measures eight candidates with three interleaved metadata preparations per route and 32-call CUDA Graphs, then selects and measures the bound route at 1, 32, 256 and 1,024 calls under unrestricted and smallest-calibrated-plan budgets. The modeled total adds one measured metadata preparation to steady-state latency times the stated number of calls. Graph capture is measured separately and is available in the CSV. Initial kernel compilation is excluded. The first-call estimate is therefore a projected cost, not a cold-start wall-time measurement.

All routes are checked against full CSR output and against FP64 on sampled rows. Independent graphs are replayed with changed Q and V. Prepared routes are verified with caller-owned output in eager and graph execution. The benchmark also asserts that each decision calls a single factory.

## Results

For unrestricted memory, the following choices were consistent across all three new seeds. Savings compare the selected route's independently measured setup plus replay estimate with four-warp CSR at 1,024 calls. They exclude graph capture.

| Mask | 1 call | 32 calls | 256 calls | 1,024 calls | Saving at 1,024 calls |
|---|---|---|---|---|---:|
| bcsstk14 | CSR 4w | CSR 4w | Full mixed 4w | Full mixed 4w | 63.73% |
| crystk01 | CSR 2w | CSR 2w | CSR 2w | CSR 2w | 10.26% |
| ca-AstroPh | CSR 4w | CSR 4w | CSR 4w | CSR 4w | 0.00% |

Across both budgets the calibrated selector matched the independently fastest path in 52 of 72 trials and was within 5% in 63 trials. The largest estimated gap was 16.76% for a one-call crystk01 batch. All 36 constrained choices fit the supplied budget in the isolated persistent-allocation measurement. Graph capture for the selected route separately took 3.69–7.85 ms. Nsight confirmed that the selected bcsstk14 route ran a single 200-CTA mixed kernel per call during replay. Results are for calibration and evaluation on the same masks at new seeds on one GPU.

## Reproduction

Set `experiment` to this directory and `matrices` to an array of the three [input archives](fixtures.sha256). The earlier [structure evaluation](../structural-route/README.md) lists source datasets.

```bash
export PYTHONPATH="$PWD/src"
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_execution_planner_check
flock -x /tmp/rtx3080-research.lock python "$experiment/bench.py" \
  --training "$experiment/../structural-route/timings.csv" \
  --matrices "${matrices[@]}" --out "$experiment/timings.csv"
```

Use one fixture and seed with `--profile` and Nsight node-level graph tracing and the `cudaProfilerApi` capture range. The benchmark profiles the prepared route for 1,024 calls under the unrestricted budget. GPU runs used the shared lock and checked for active CUDA compute processes. Windows telemetry was not continuously sampled.

[Measured decisions](timings.csv) · [Nsight selected route](nsys-kernels.csv) · [GPU telemetry](telemetry.csv)
