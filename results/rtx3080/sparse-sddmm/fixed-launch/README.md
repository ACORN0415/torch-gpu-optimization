# Fixed-buffer SDDMM on RTX 3080

[한국어](README.ko.md)

`sampled_dot_hybrid(..., out=...)` accepts a non-aliasing, contiguous FP32 CSR output vector. `bind_sampled_dot_hybrid(..., out=...)` prepares the Tensor Core, flat SIMT, segmented and fused queue launches once and returns a zero-argument callable. Both write the original CSR order. The bound call uses the current stream on the input device. Keep the plan, buffer layouts and addresses fixed through graph replay. Features may change in place. Materialize PyTorch lazy-negative views before use.

The matched controls are ordinary output allocation, a reused output with validation per call, and a reused output with the launch sequence prepared once. Host submission timings exclude the trailing synchronization and may include driver waiting. Synchronized eager wall time includes GPU completion. CUDA Graph timing uses GPU events. Each method uses the same queue geometry within a comparison.

## Reproduce

Run from the repository root with the [source environment](../../../../README.md#repository-layout).

```bash
python results/rtx3080/sparse-sddmm/fixed-launch/check.py
module=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_launch_bind_bench
for dtype in fp16 bf16; do
  python -m "$module" --shape 1024 2048 --widths 17 64 73 128 --input-dtype "$dtype" \
    --pitch-padding 8 --out "synthetic-small-$dtype.csv"
  python -m "$module" --shape 4096 8192 --widths 73 128 --input-dtype "$dtype" \
    --queues fused --grouping key-row-major --out "synthetic-key-group-$dtype.csv"
  for matrix in bcsstk17.tar.gz email-Eu-core.txt.gz wiki-Vote.txt.gz; do
    python -m "$module" --matrix "results/local/spmm-matrices/$matrix" --widths 64 73 128 \
      --input-dtype "$dtype" --queues fused --out "${matrix%%.*}-$dtype.csv"
  done
done
```

## RTX 3080 results

The 138 trials use FP16 and BF16 feature matrices, synthetic shapes 1024×2048 and 4096×8192, three public masks, three seeds and feature widths 17 to 128. Flat, split and fused queues and key-major grouping are covered. Each timed method passed the same-output check before and after changing both inputs in a CUDA Graph. The independent GPU check covers 24 rectangular pitched-input cases, output guard elements, a side stream, rejected output aliases and lazy-negative features. [Validation](correctness.txt)

| Matched paths | Host submit improvement | Synchronized eager improvement | Graph GPU improvement |
| --- | ---: | ---: | ---: |
| Allocate → reuse output | 2.94% (121/138) | 3.28% (120/138) | −0.01% (38/138) |
| Reuse output → prebound | 46.68% (138/138) | 45.18% (138/138) | 0.00% (64/138) |
| Allocate → prebound | 48.71% (138/138) | 47.07% (138/138) | 0.00% (40/138) |

The figures use the median of per-seed latency ratios. Parentheses report how often the candidate was faster. Reusing avoids requesting a fresh four-byte-per-edge output from PyTorch on each call and retains the caller's buffer. On bcsstk17 this buffer is 1,714,600 bytes. The eager effect was smaller on the GPU-bound bcsstk17 BF16 width-73 case, with reused output moving from 145.34 to 141.33 µs after binding. [Paired comparisons](paired.csv) · [Raw trials](raw/) · [Source and input hashes](environment.json)

Nsight Systems recorded 32 Tensor Core and 32 SIMT launches for each path in that bcsstk17 case. The reused-output and prebound kernel medians were 9.03 and 9.02 µs for Tensor Cores and 136.79 and 136.77 µs for SIMT. The bound launch sequence preserved the GPU work while reducing host submission time in the suite. [Nsight summaries](profile/)
