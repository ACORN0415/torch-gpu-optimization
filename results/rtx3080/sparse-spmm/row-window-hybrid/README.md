# Row-window Tensor Core and SIMT SpMM

This prototype tests the row partitioning idea from [RSH-SpMM](https://arxiv.org/abs/2603.08734) on SM86 using a simpler fixed-window format. A window of 16 consecutive rows is eligible if it has at least 256 entries sharing at most 64 distinct columns. The kernel gathers current CSR values into a 16×64 tile and multiplies a gathered dense operand with FP32 accumulation. Other rows use the existing CSR CUDA-core routine. Both groups write disjoint rows of the original output in one launch. The prototype expects finite FP16 or BF16 inputs and reuses a fixed-mask plan.

The synthetic fixture has 32 entries per row, and 75% of row windows share a 32-column neighborhood. Public matrix masks are from [SuiteSparse bcsstk17](https://sparse.tamu.edu/HB/bcsstk17) and [SuiteSparse cage12](https://sparse.tamu.edu/vanHeukelum/cage12). Values are randomized FP16 for every mask. The matched FP16 control reads the same values and dense features, using only the CSR branch. FP32 comparators receive exact FP32 representations of the FP16 inputs, prepared outside timing.

RTX 3080 Graph event and synchronized eager timings pool three processes with 12 timing batches per method and clock per process and 12 calls per batch. Plan construction, dtype conversions and JIT compilation are outside steady state.

Pooled medians in µs.

| Mask | Output width | Tensor Core entries | FP16 CSR Graph → hybrid | FP16 CSR eager → hybrid |
| --- | ---: | ---: | ---: | ---: |
| Synthetic | 64 | 75.0% | 30.12 → 17.96 | 67.14 → 67.17 |
| Synthetic | 128 | 75.0% | 56.19 → 29.27 | 68.91 → 70.52 |
| bcsstk17 | 64 | 1.5% | 51.11 → 50.26 | 67.60 → 70.14 |
| cage12 | 64 | 0% | 447.40 → 447.48 | 438.24 → 440.98 |

The synthetic Graph reductions were 40.4% and 47.9%. The synthetic plan used 1,680,896 bytes and took 27–29 ms median to prepare and upload. bcsstk17 qualified 14 windows and used a 103,984-byte plan. Its 1.7% pooled Graph reduction did not carry over to eager. No cage12 windows qualified, and FP32 CSR with two warps was the fastest measured control on that mask (326.31 µs Graph).

Nsight Systems captured 32 calls on synthetic width 64. Each path used one kernel. Medians were 13.83 µs for the hybrid and 28.36 µs for the FP16 CSR control. Triton's emitted PTX for SM86 contains FP16 Tensor Core instructions with FP32 accumulation (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32). [Nsight summaries](profile/)

The largest absolute error across measured paths was 9.54e-6 against PyTorch CSR. Partial final tiles, width 67, FP16 and BF16 passed separate CUDA Graph replay checks with changed operands and a poisoned output.

```sh
for phase in 1 2 3; do
  for width in 64 128; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --width "$width" --phase "$phase" \
      --out "results/local/spmm-hybrid/synth-v$width-$phase"
  done
  for matrix in bcsstk17.tar.gz cage12.tar.gz; do
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --matrix "results/local/spmm-matrices/$matrix" \
      --phase "$phase" --out "results/local/spmm-hybrid/$matrix-$phase"
  done
done
```

[Trimmed Tensor Core K tiles and automated SpMM suites](k-buckets/)
