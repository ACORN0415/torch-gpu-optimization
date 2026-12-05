# Vectorized CPU planning for Tensor Core SpMM

[한국어](README.ko.md)

The clustered CSR planner computes each row's most frequent neighbor with NumPy segmented reductions. Ties still select the first neighbor in CSR order. Key counts use a bounded histogram when the key range fits within the nonzero count, and a sparse-friendly unique/count path otherwise. The greedy grouping still follows the same stable order, accepting at most 16 rows and 64 distinct keys per tile. Window construction reuses the existing key union and gathers edge positions without building one NumPy array per row.

The benchmark compares the prior planner (`aeab77f`) and the new planner (`7a85dac`) in the same process, with a rotated invocation order. Every CPU plan was compared exactly, including the tile mapping, neighbor indices, residual rows and plan byte count. The targeted differential check covers empty rows, wide degree boundaries, sparse high column IDs, clustered and natural plans, both map encodings and invalid tiled rows.

CPU plan timings pool 21 measurements per fixture across three processes. Traced peak memory covers allocations seen by Python's `tracemalloc` during a separate call. It does not measure whole-process RSS. Tuner timings include CPU construction, transfer, capturing and measuring the CUDA candidates. They pool nine warmed timings per planner across three processes, and separately check GPU output after changing the feature input.

## Results

Values are baseline → vectorized. Tuning was measured on the RTX 3080 with PyTorch 2.14.1+cu126 and NumPy 2.2.6.

| Matrix | CPU planning (ms) | Warmed tuning (ms) | Traced CPU peak (MiB) |
| --- | ---: | ---: | ---: |
| bcsstk17 | 163.62 → 97.00 | 216.58 → 150.93 | 13.83 → 4.21 |
| ca-GrQc | 23.22 → 11.12 | 61.75 → 49.79 | 1.15 → 0.59 |
| p2p-Gnutella31 | 85.67 → 43.86 | 112.89 → 73.97 | 6.21 → 2.03 |
| cage12 | 846.02 → 481.65 | — | 67.94 → 19.68 |

CPU planning medians decreased by 41–52%, and warmed tuning decreased by 19–35% on the three GPU cases. Cage12, with about 2.03 million entries, was measured for CPU planning only. Every final plan tensor matched the original. The GPU candidates and their kernels are unchanged. The timing-based selector can still choose a different candidate when latencies are close; the test checks that the outputs agree even in that case.

Nsight captured 32 bcsstk17 graph replays per planner using the same fixed `hybrid-packed-8` method. Both grids had 1,795 CTAs with 64 threads per CTA and 68 registers per thread. Kernel medians were 16.86 and 16.74 µs. [Matched profiles](profile/)

## Reproduce

```bash
git show aeab77f:sparse_spmm_hybrid.py > /tmp/spmm-planner-baseline.py
python -c 'from pathlib import Path; from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_plan_bench import check_plans, reference_planner; check_plans(reference_planner(Path("/tmp/spmm-planner-baseline.py")))'
for phase in 1 2 3; do
  for spec in 'bcsstk17.tar.gz 64' 'ca-GrQc.txt.gz 64' 'p2p-Gnutella31.txt.gz 32'; do
    read -r matrix width <<< "$spec"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_plan_bench --baseline /tmp/spmm-planner-baseline.py \
      --matrix "/path/to/matrices/$matrix" --with-tune --width "$width" \
      --phase "$phase" --out "${matrix%%.*}-$phase"
  done
  OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_plan_bench --baseline /tmp/spmm-planner-baseline.py \
    --matrix /path/to/matrices/cage12.tar.gz --phase "$phase" --out "cage12-$phase"
done
```

For Nsight Systems, add `--profile baseline` or `--profile vectorized` to the bcsstk17 command. Both use `--profile-method hybrid-packed-8` by default. Use `--trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop`.

[Correctness checks](correctness.txt)
