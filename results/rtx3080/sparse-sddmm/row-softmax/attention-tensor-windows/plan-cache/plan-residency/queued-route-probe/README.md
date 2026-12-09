# Queuing the CSR attention probe before the GPU starts it

[한국어](README.ko.md)

The prior eager probe showed that CPU submission gaps can distort how CUDA event intervals rank short attention kernels. This comparison evaluates matched single-round eager probes with and without a GPU-side delay. The delayed probe queues a bounded six-million-cycle `torch.cuda._sleep`, records a marker after it, and enqueues two calls per candidate, bracketed with CUDA events. After submitting every call, the host checks whether the marker has completed, then waits once for the timed work. An incomplete marker confirms the candidate work was submitted before the timing sequence began. The probe's wall cost includes the delay and all submission. The existing combined CUDA Graph probe serves as a separate comparator, with six replays of four calls per candidate. The order of the three methods rotates by seed.

## Results on RTX 3080

The experiments cover seven masks (including one without any Tensor Core windows), two BF16 V widths (32 and 67), and three seeds. All paths use BF16 Q/K width 33, resident plans, and the same FP32 output. Independent timing uses separate 32-call CUDA Graphs on changed Q/V in nine shuffled rounds. Whole outputs match CSR and sampled rows match FP64.

| Probe | Median wall cost | Exact fastest choices | Within 5% of fastest | Max latency gap | Net-positive at 256 calls | 1,024-call median net saving |
|---|---:|---:|---:|---:|---:|---:|
| Short eager | 2.86 ms | 19/42 | 28/42 | 282.11% | 17/42 | 12.09% |
| Queued eager | 4.39 ms | 24/42 | 35/42 | 58.89% | 14/42 | 15.35% |
| Queued with fallback | 4.39 ms | 23/42 | 32/42 | 58.89% | 12/42 | 10.47% |
| Combined graph | 16.04 ms | 28/42 | 37/42 | 19.47% | 0/42 | −9.95% |

The queued probe finished submitting before the marker in 36 of 42 trials. The fallback row includes the same probe cost and uses four-warp CSR whenever the marker has already completed. Neither queued variant gained at 64 calls after charging probe wall cost. The worst queued miss passed the marker check on bcsstk14 at V=67, seed 109, choosing a 20.00 µs route versus the 12.59 µs steady winner. Confirming submission alone still leaves measurement-order and warm-up effects. The queued method reduced wall time by a paired median 72.79% versus the combined graph, but cost 66.21% more than short eager. Initial kernel compilation, allocation of model tensors and plan preparation are outside the probe time.

Nsight traced a 3.51 ms delay kernel in both queued cases. On bcsstk14 the median gap between attention kernels fell from 5.60 to 2.05 µs; the maximum fell from 1,285.52 to 77.80 µs. On wiki-Vote the median moved from 2.05 to 1.73 µs and the maximum from 38.62 to 7.33 µs. These are separate traced runs. The cycle count uses a private PyTorch API and is hardware- and clock-dependent. The production caller continues to choose the execution path explicitly.

## Reproduction

Set `experiment` to this directory and `matrices` to a bash array of the seven [input archives](fixtures.sha256). The [structural evaluation](../structural-route/README.md) lists the public sources. From the repository root run the following.

```bash
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/../resident-probe/bench.py" \
  --compare-queue --paired-warps --value-widths 32 67 --matrices "${matrices[@]}" \
  --out "$experiment/timings.csv"
python "$experiment/../combined-route-probe/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
```

To profile, use one fixture, width and seed with `--paired-warps --profile queued-probe` or `--profile short-eager-probe`. Use the Nsight Systems `cudaProfilerApi` capture range. GPU timings and profiles ran under the shared lock after checking the compute process list. Windows telemetry was not continuously sampled.

[Raw timings](timings.csv) · [Per-seed decisions](summary.csv) · [Nsight kernel gaps](nsys-queue.csv) · [GPU telemetry](telemetry.csv)
