# Measured CSR SpMM selection for repeated inference

[한국어](README.ko.md)

`tune_csr_spmm` selects an implementation for a fixed CPU CSR structure and CUDA FP16 or BF16 input layout. Candidates include one-row CSR, fixed short-row groups, and Tensor Core windows with optional packed residuals. The tuner excludes Tensor Core candidates when CSR columns are unordered or repeated. The output is FP32. The selected implementation reads the original CUDA values tensor on every call, so in-place value updates work without rebuilding the plan.

```python
from torch_gpu_optimization.sparse.spmm.sparse_spmm_tune import tune_csr_spmm

spmm = tune_csr_spmm(cpu_offsets, cpu_columns, gpu_values, gpu_features)
output = spmm(gpu_features)
spmm(next_features_same_layout, out=output)
```

Tuning must happen outside graph capture. The returned callable supports graph capture and can accept a contiguous, non-aliasing FP32 output. Tune again if the CSR structure or feature shape, strides, dtype, or device changes. Supply finite input values. The selector optimizes graph replay rather than Python eager dispatch.

All candidates warm up before capture. They use a shared output allocation and share unchanged hybrid tile buffers. Graphs are captured on a stream belonging to the input device and replayed sequentially after warmup. Candidate plans and graphs are released after the lowest measured median is selected.

The benchmark records first and second tuning wall time in each of three independent processes, including CPU planning, upload, warmup, capture and replay. The first call may use already populated Triton disk caches. CUDA allocator counters measure additional live and peak tensor bytes above the inputs. This excludes driver allocations and reserved allocator blocks. Final replay timing uses another feature tensor with the same layout and different values. It reports all candidate controls and the chosen implementation. The exact CPU FP64 reference and graph checks use reproducible integer operands on four public masks, with GPU cases also covering FP16/BF16 and pitched inputs.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, benchmark source `9c2a8e9`.

## Results

Replay times pool 27 batches per row and are in µs. First and repeat tuning times are medians across processes, in ms. Memory is the additional peak and retained CUDA tensor memory during repeat tuning, in MiB. Break-even divides the full repeat tuning wall time by the per-call replay savings versus one-warp CSR. It does not subtract the baseline's own setup cost.

| Matrix | One-warp CSR | Selected | First tune | Repeat tune | Peak / retained | Break-even calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 43.99 | 17.82 | 567.5 | 222.9 | 6.29 / 3.48 | 8,516 |
| ca-GrQc | 22.73 | 16.55 | 406.8 | 66.1 | 7.08 / 0.31 | 10,695 |
| p2p-Gnutella31 | 37.40 | 25.27 | 455.2 | 114.7 | 9.16 / 1.04 | 9,462 |
| ca-HepTh | 42.93 | 36.11 | 467.4 | 124.2 | 18.38 / 0.72 | 18,207 |

Every selected path was within 2.6% of the fastest candidate's independently measured median in the same process. The selected path used hybrid residual packing on bcsstk17 and standalone packing on the three graph masks. Bcsstk17's original compact hybrid measured 18.17 µs, so recouping repeat tuning against that already optimized path takes about 640,000 calls. The amortization numbers are estimates from this device and workload, and depend on reuse and what setup the baseline already performs.

Nsight captured 32 calls each. The selected bcsstk17 hybrid and p2p-Gnutella31 standalone packed paths each launched one kernel, with medians of 16.66 and 24.35 µs. [Profiles](profile/)

## Reproduce

```bash
python -c 'from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_tune_bench import check_tuned_spmm; check_tuned_spmm()'
for phase in 1 2 3; do
  for spec in 'bcsstk17.tar.gz 64' 'ca-GrQc.txt.gz 64' 'p2p-Gnutella31.txt.gz 32' 'ca-HepTh.txt.gz 64'; do
    read -r matrix width <<< "$spec"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_tune_bench --matrix "/path/to/matrices/$matrix" \
      --width "$width" --phase "$phase" --out "${matrix%%.*}-w$width-$phase"
  done
done
```

Run Nsight Systems with `--trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop` and add `--profile` to trace the selected implementation.

[Focused correctness checks](correctness.txt)

[Vectorized CPU construction of Tensor Core tile plans](vectorized-planner/)

[Shorter CUDA Graph measurement budgets](measurement-budget/)
