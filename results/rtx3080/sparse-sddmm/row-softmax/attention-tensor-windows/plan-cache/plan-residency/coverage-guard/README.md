# Testing a coverage cutoff for resident CSR attention

[한국어](README.ko.md)

The preceding experiment measured the cost of trying multiple CUDA Graph paths on each new graph. Here a rule uses Tensor Core edge coverage from an existing CPU plan to choose between online CSR and mixed hybrid attention. It requires no GPU probe. We froze the cutoff at **19.903417%** before timing the evaluation masks. This is the midpoint between the largest coverage with a nonpositive median mixed saving (cage12, 9.12%) and the smallest coverage with a positive median saving (bcsstk16, 30.69%) in the seven [calibration graphs](../resident-probe/timings.csv).

## Evaluation

We used the same RTX 3080 kernels, BF16 inputs (Q/K width 33 and V width 67), and FP32 output as in the calibration. Plans were GPU resident. Each of three seeds used nine shuffled rounds on separate 32-call CUDA Graphs, with two replays per measurement. We compared against always choosing online CSR and against the fastest measured candidate, including split hybrid when applicable. Eager and replay outputs matched CSR over all rows, and sampled rows matched the FP64 reference.

Five other real masks (ca-GrQc, ca-HepTh, p2p-Gnutella08, p2p-Gnutella31, and nips) yielded zero Tensor Core windows for this plan. They exercised the CSR fallback. Eight generated masks stress the cutoff around the boundary. All have 8,192 rows and 16 distinct edges per row. A fixed fraction of 16-row windows samples from a shared pool of 32 or 128 keys. The other windows sample from all 8,192 keys. The two key pool sizes probe the effect of locality at matched edge allocation and row degree.

| Key pool | Edge coverage | Chosen path | Median saving vs CSR | Median gap to fastest |
|---:|---:|---|---:|---:|
| 32 | 12.5% | CSR | 0.00% | 0.00% |
| 32 | 25.0% | Mixed | 9.64% | 0.00% |
| 32 | 50.0% | Mixed | 31.74% | 0.00% |
| 32 | 87.5% | Mixed | 68.78% | 0.00% |
| 128 | 12.5% | CSR | 0.00% | 0.00% |
| 128 | 25.0% | Mixed | −21.57% | 23.15% |
| 128 | 50.0% | Mixed | 5.46% | 12.42% |
| 128 | 87.5% | Mixed | 44.53% | 0.00% |

The rule matched the fastest path in 17 of 24 synthetic trials. At 25% coverage it chose mixed for both key pools. The fraction of populated slots in padded Tensor Core windows was 50.0% for the 32-key case and 12.5% for the 128-key case. With the larger pool, split beat mixed in all three seeds and also beat CSR. At 50% coverage with that pool, split again beat mixed in every seed. Edge coverage alone therefore obscures cases where launch mode and window padding matter. The one-cutoff policy remains in the evaluation script.

At 25% coverage both mixed kernels launched 1,664 CTAs per call. Nsight reported 168 registers per thread and 10 KiB shared memory per CTA with the 32-key pool, versus 226 registers and 40 KiB with the 128-key pool. For the latter mask, split confined those higher resource requirements to 128 window CTAs. Its 1,536 residual CTAs used 168 registers and 2 KiB. These are launch resource counts. Achieved occupancy was outside the trace.

This uses metadata from plans that already exist. Plan construction and upload are outside the measured totals. The real holdouts all lack eligible windows at the tested settings, and the synthetic masks belong to one controlled family. Evaluation covers one GPU. Timings and profiling ran under the shared lock with no listed CUDA compute process before launch. Windows telemetry was not continuously sampled.

## Reproduction

From the repository root, set `experiment` to this directory, `fixtures` to a generated-fixture directory and `snap` to the directory of SNAP archives. Pass the Matrix Market nips fixture to the generator. The [checksums](fixtures.sha256) identify the exact inputs.

```bash
python "$experiment/make_fixtures.py" "$fixtures" --matrix-market /path/to/nips.mtx
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/../resident-probe/bench.py" \
  --steady-only --matrices "$fixtures"/nips.tar.gz "$fixtures"/locality-*.txt.gz \
  "$snap"/{ca-GrQc,ca-HepTh,p2p-Gnutella08,p2p-Gnutella31}.txt.gz --out "$experiment/timings.csv"
python "$experiment/evaluate.py" "$experiment/../resident-probe/timings.csv" \
  "$experiment/timings.csv" "$experiment/summary.csv"
```

[Raw timings](timings.csv) · [Per-seed results](summary.csv) · [Nsight launches](nsys-kernels.csv) · [GPU telemetry](telemetry.csv)
