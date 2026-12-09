# Measuring the cost of probing resident CSR attention paths

[한국어](README.ko.md)

A previous graph-disjoint evaluation transferred calibrated costs from the graph with the closest Tensor Core edge coverage. It missed the fast hybrid path on bcsstk16. This experiment compares a short measurement on the target graph against independently timed CUDA Graph execution.

## Results on RTX 3080

Online CSR, mixed hybrid and split hybrid used the same compact BF16 inputs (Q/K width 33, V width 67), FP32 output buffer and four SIMT warps. The hybrid variants shared one plan (minimum 128 edges per window, adaptive key tiles up to 128, compact key IDs). Both plans were already resident. Each of three seeds measured all three paths on the same data in shuffled order. The probe captured four calls per graph and took the median of three timing rounds. Independent evaluation used separate 32-call captures, changed Q and V in place, and timed nine shuffled rounds. For both stages, each timing round replayed each graph twice. Candidate output matched CSR across all rows in eager execution and after replay. Sampled rows, including the eight highest-degree rows, matched an FP64 reference.

| Graph | Probe choice across three seeds | Probe wall median | Max gap to independent fastest | Median steady saving vs CSR | Median break-even calls | Net saving at 1,024 calls |
|---|---|---:|---:|---:|---:|---:|
| bcsstk16 | Mixed ×3 | 14.69 ms | 0.00% | 33.55% | 241 | 25.67% |
| bcsstk17 | Mixed ×3 | 17.93 ms | 0.00% | 68.42% | 76 | 63.37% |
| bcsstk18 | Mixed ×2, split ×1 | 11.96 ms | 2.39% | 48.37% | 164 | 40.64% |
| ca-AstroPh | CSR ×3 | 39.45 ms | 0.00% | 0.00% | — | −8.40% |
| cage12 | CSR ×3 | 148.07 ms | 0.00% | 0.00% | — | −7.59% |
| email-Eu-core | CSR ×3 | 8.50 ms | 0.00% | 0.00% | — | −25.68% |
| wiki-Vote | Mixed ×3 | 15.03 ms | 4.56% | −4.13% | — | −14.73% |

The probe selected the independently fastest path in 17 of 21 trials. On wiki-Vote it selected mixed in every trial, while online CSR won all three independent timings. After charging capture, replay and selection once, every graph had a negative median net saving at 64 calls. At 256 calls the median was positive on the three structural matrices, although bcsstk16 and bcsstk18 each had a seed whose probe took over 125 ms. The first seed per graph can incur extra capture overhead even after eager warm-up. Break-even is computed per trial as probe wall time divided by positive per-call savings, rounded up. The table summarizes trial medians. This is a warmed-kernel, resident-plan experiment on SM86. It does not account for cold compilation or plan creation and upload, and does not establish a policy for other GPUs. Production dispatch was kept out of this experiment.

In a 32-call bcsstk16 trace, online CSR launched one 4,658-CTA kernel per call. Mixed launched one 3,122-CTA kernel. Split launched a 3,005-CTA SIMT kernel and two Tensor Core kernels (116 and 1 CTAs). All used 128 threads per CTA.

## Reproduction

Use the [fixture checksums](fixtures.sha256) to identify the input archives. From the repository root, pass this directory as `experiment` and a list of input paths as `matrices`. Use the shared lock when running on the RTX 3080.

```bash
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/bench.py" \
  --matrices "${matrices[@]}" --out "$experiment/timings.csv"
python "$experiment/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
```

Use one fixture, one seed and `--profile MODE` within Nsight Systems with CUDA graph node tracing and the `cudaProfilerApi` capture range to inspect launches. Compute process list was empty before timing and profiling. Both NVIDIA snapshots reported P0 and 1–3% utilization. Windows telemetry was not continuously sampled.

[Raw timings](timings.csv) · [Per-seed costs](summary.csv) · [Nsight launches](nsys-kernels.csv) · [Telemetry](telemetry.csv)
