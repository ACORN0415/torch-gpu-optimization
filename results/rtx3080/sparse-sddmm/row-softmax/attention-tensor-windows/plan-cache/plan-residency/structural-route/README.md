# Testing structure-based CSR attention route selection on unseen masks

[한국어](README.ko.md)

This experiment tests whether metadata from a resident plan can choose between the existing CUDA execution paths without probing the target graph. Both policies learn a relative per-call latency from earlier measurements on the same GPU and V width. They use the median latency ratio to four-warp CSR from the three nearest calibration masks. The coverage policy compares Tensor Core edge coverage alone. The structure policy also compares window density (populated slots divided by padded slots), the logarithm of maximum residual degree, and the logarithm of rows per SM. Distances use training-set standard deviations. Candidates are online CSR, full mixed, split hybrid and 64-key-limited mixed, each with two or four warps where eligible. Masks without windows only use the two CSR configurations. The evaluation rule and fixture hashes were committed as `6fc281a` before GPU measurement.

## Method

The calibration was the previously recorded suite of nine masks. The held-out suite consists of distinct CSR masks with four Matrix Market archives and three SNAP graphs. The held-out set has structural matrices and low or absent window coverage. Some structural matrices share a family with earlier cases. The split is by mask, and we do not claim independence by graph family.

Timing used resident plans on the RTX 3080, compact BF16 inputs with Q/K width 33 and V widths 32 and 67, and a caller-owned FP32 output. The same seeds and nine shuffled 32-call Graph timing rounds per seed were used for all routes. Each round replayed each candidate twice. Whole-output comparison against CSR and FP64 sampled-row validation were performed before and after changing Q and V and replaying the graphs. Candidate timing, initial compilation and plan costs are separate. The policies only estimate steady-state CUDA Graph latency after a plan exists.

## Results

Each cell summarizes 42 held-out graph-width-seed combinations. Regret is latency above the fastest measured candidate in the same trial. Exact agreement is sensitive to timing noise when two routes launch the same kernel sequence, as occurred on some fully covered masks.

| Policy | Exact fastest choices | Median regret | Maximum regret | Median saving vs CSR 4w | Worst change vs CSR 4w |
|---|---:|---:|---:|---:|---:|
| Always CSR 4w | 10/42 | 21.74% | 347.26% | 0.00% | 0.00% |
| Coverage | 16/42 | 2.55% | 113.54% | 11.67% | −31.58% |
| Structure | 9/42 | 14.52% | 299.81% | −0.35% | −64.68% |

At V=67 on bcsstk14, the structure model paired the mask with two synthetic donors and selected the limited mixed two-warp route. At seed 83 it took 49.95 µs versus 12.49 µs for full mixed four-warp. Coverage alone selected that faster route. For crystk01, the structure model selected the fastest route at V=67 in the same seed. The coverage model still chose the wrong warp count on nasa1824 at V=32. Both models selected two-warp CSR on the no-window ca-GrQc mask at V=67, where four warps were faster. Neither policy is suitable for default dispatch on this evidence.

The V=67 traces exposed different execution shapes. bcsstk14 full mixed ran one 200-CTA kernel. Limited mixed ran separate 100-CTA mixed and 100-CTA window kernels. crystk01 had only 128-key windows, so the same key limit fell back to split dispatch with 4,391 CSR CTAs and 30 Tensor Core CTAs. The coverage and density features do not encode these launch counts directly.

## Reproduction

From the repository root set `experiment` to this directory and `matrices` to the seven [input archives](fixtures.sha256). See the SuiteSparse collection for [bcsstk14](https://sparse.tamu.edu/HB/bcsstk14), [crystk01](https://sparse.tamu.edu/Boeing/crystk01), [nasa1824](https://sparse.tamu.edu/Nasa/nasa1824) and [nos3](https://sparse.tamu.edu/HB/nos3). The SNAP fixtures are [email-Eu-core](https://snap.stanford.edu/data/email-Eu-core.html), [ca-AstroPh](https://snap.stanford.edu/data/ca-AstroPh.html), and [ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html).

```bash
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/../resident-probe/bench.py" \
  --steady-only --paired-warps --value-widths 32 67 --matrices "${matrices[@]}" \
  --out "$experiment/timings.csv"
python "$experiment/evaluate.py" "$experiment/../mixed-window-warps/timings.csv" \
  "$experiment/timings.csv" "$experiment/selection.csv"
```

The Nsight comparison uses V width 67 and seed 83 with one fixture and one profile mode per run. Timing and profiling used the shared lock and checked for active CUDA compute processes at launch. Windows telemetry was not continuously sampled.

[Raw timings](timings.csv) · [Per-seed decisions](selection.csv) · [Nsight launches](nsys-kernels.csv) · [GPU telemetry](telemetry.csv)
