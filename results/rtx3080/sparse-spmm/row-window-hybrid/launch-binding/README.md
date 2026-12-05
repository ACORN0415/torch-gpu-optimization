# Fixed hybrid SpMM launch binding on RTX 3080

[한국어](README.ko.md)

`bind_hybrid_spmm` takes a preallocated output and validates the fixed tensors, output layout, work order, and launch parameters once. It returns a zero-argument callable that reuses the Triton launcher and arguments. The callable runs on the bound device's current PyTorch CUDA stream. Warm it before CUDA Graph capture and keep buffers and their layouts and storage addresses fixed during use. Update dense input contents in place and synchronize uses of the output across streams. Rebind after replacing a plan or any buffer. The empty-run planner exposes the same preparation through `prebind_launch=True` on its combined SpMM paths.

## Paired measurements

Three real matrices (ca-GrQc, ca-HepTh, wiki-Vote) and one synthetic matrix were measured with FP16 and BF16 inputs, widths 17 to 137, and three seeds per configuration. There were 90 trials and 1,620 method and clock records. Each measurement used nine randomized timing batches of 32 products. CPU submission time times the batch up to the last launch submission, with synchronization outside the interval. It includes any driver waiting during submission. Synchronized eager wall time includes device completion. Graph GPU time is measured with CUDA events. Both sides in each row launch the same kernels on the same fixed buffers.

| Matched paths | Host submission improvement | Eager wall improvement | Graph GPU improvement |
| --- | ---: | ---: | ---: |
| Grouped row-ID fill | 54.87% (90/90) | 46.13% (86/90) | 0.24% (48/90) |
| Empty-run fill in combined grid | 55.73% (90/90) | 48.49% (88/90) | 0.06% (46/90) |
| Empty-run fill in a separate kernel | 44.83% (90/90) | 41.95% (87/90) | −0.18% (35/90) |

Improvements are one minus the median per-trial ratio. Parentheses count trials with lower latency. The overall results support a host-path gain with approximately equal GPU replay time. [Paired cases](paired.csv) · [Raw measurements](raw/)

For the FP16 ca-GrQc width-79 sample, Nsight Systems recorded 32 launches in each grouped path with the same kernel median of 29.73 µs. The combined empty-run paths also launched 32 kernels each and recorded 26.39 and 26.58 µs. In addition to the sweep's poisoned-output and changed-input replay checks, the release checks cover strided output, work-order permutations, compact and wide descriptors, and repeated launches with alternate CUDA streams against FP64 references. [Nsight Systems summaries](profile/) · [Validation](correctness.txt)

## Reproduce

The example uses the [source environment](../../../../../README.md#repository-layout).

```bash
module=torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_launch_bind_bench
for dtype in fp16 bf16; do
  for matrix in ca-GrQc ca-HepTh wiki-Vote; do
    python -m "$module" --matrix "results/local/spmm-matrices/$matrix.txt.gz" \
      --widths 64 67 79 137 --input-dtype "$dtype" --out "$matrix-$dtype.csv"
  done
  python -m "$module" --layout runs --shape 8192 8192 --widths 17 67 129 \
    --input-dtype "$dtype" --out "synthetic-$dtype.csv"
done
python results/rtx3080/sparse-spmm/row-window-hybrid/launch-binding/check.py
```

The full timing sweep ran in a separate launch-binding worktree with int64 run descriptors. The compact-descriptor path was merged after that sweep. [Source and fixture hashes](environment.json)
