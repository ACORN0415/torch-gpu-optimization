# Reuse packed CSR attention launch geometry

[한국어](README.ko.md)

Packed, online and split CSR attention now reuse launch metadata for fixed degree bands. The bounded Python cache holds up to 128 layouts of integer tuples, including the per-band split counts when an exact edge-slot plan is supplied.

For bcsstk17, ca-GrQc and wiki-Vote, the benchmark pairs the cached implementation with the original inline layout assembly from `29211a6`. It uses BF16 Q/K and values with widths 33 and 67, caller-supplied FP32 output, a fixed CUDA empty-row index, three seeds and 11 shuffled timing rounds per condition. The four schedules exercise ordinary packing, online softmax, fixed split slots and exact split slots with aligned workspace. Median reductions over the 36 paired conditions are below. A positive number is a reduction in time.

| Metric | Median reduction | Faster |
| --- | ---: | ---: |
| Eager CPU submission per call | 9.30% | 34/36 |
| Synchronized eager wall time per call | 1.97% | 24/36 |
| Capture of 32 calls | 7.18% | 35/36 |
| CUDA Graph replay time per call | −0.07% | 17/36 |

Both implementations matched bitwise on the full output in eager mode and after replay with updated Q and V. Sampled rows, including the highest-degree rows, matched the reference within tolerance. All six groups in the pitched attention regression check passed. Timings reflect a warm layout cache and resident inputs. The RTX 3080 was locked through the benchmark and regression check. WSL reported 56% utilization at the first sample, with an empty CUDA compute-process list. Windows desktop activity was not sampled continuously.

In the bcsstk17 exact-slot schedule, Nsight Systems recorded 128 launches of each of the packed and merge kernels in both traces. The CTA grids, threads per CTA, registers and shared memory matched. Profile with one fixture and seed, `--profile slots:inline` or `--profile slots:cache`, and Nsight Systems options `--cuda-graph-trace=node --capture-range=cudaProfilerApi`.

## Reproduce

Run from the repository root with the project on `PYTHONPATH`. Set `MATRICES` to the directory containing the archives listed in the fixture hashes.

```sh
bench=results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/plan-cache/plan-residency/packed-grid-cache
scratch=$(mktemp -d)
git show 29211a6:src/torch_gpu_optimization/sparse/attention/sparse_row_softmax.py > "$scratch/inline_grid.py"
export PYTHONPATH="$PWD/src"
flock -w 60 /tmp/rtx3080-research.lock python "$bench/bench.py" \
  --baseline "$scratch/inline_grid.py" --out "$scratch/timings.csv" \
  --matrices "$MATRICES/bcsstk17.tar.gz" "$MATRICES/ca-GrQc.txt.gz" "$MATRICES/wiki-Vote.txt.gz"
python "$bench/summarize.py" "$scratch/timings.csv" "$scratch/summary.csv"
```

[Raw timing rounds](timings.csv) · [Paired results](summary.csv) · [Fixture hashes](fixtures.sha256) · [Regression check](pitch-check.txt) · [GPU telemetry](telemetry.csv) · [Nsight launches](nsys-kernels.csv)
