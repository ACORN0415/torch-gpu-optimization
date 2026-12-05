# Tensor Core and SIMT SDDMM on RTX 3080

A reusable plan sends natural 16 × 16 tiles with at least 128 sampled entries to a Triton Tensor Core kernel. A SIMT kernel computes the remaining CSR entries. Both write FP32 values in original CSR order. If no tiles qualify, the SIMT kernel writes directly in CSR order with no destination map. The density split is inspired by [Libra](https://arxiv.org/html/2506.22714v2) and [block-structured SDDMM reordering](https://link.springer.com/article/10.1007/s11227-026-08606-2). This experiment measures the split on SM86 against local controls.

The synthetic masks are 4096 × 4096. Block has 256 full tiles and 65,536 entries. Mixed adds irregular entries to the block mask. Irregular has 16 samples per row and no qualifying tiles. Both Triton paths consume the same BF16 tensors. PyTorch CSR consumes preconverted FP32 tensors with the same values and TF32 disabled. All timed outputs passed against an FP64 per-edge reference at atol and rtol of 2e-5. Additional checks cover FP16 rectangular tiles, odd feature widths, empty masks and repeated CUDA Graph evaluation with changed inputs.

Pooled medians in µs from three processes, 24 samples per cell. Graph latency is measured with CUDA events and excludes capture. Eager latency is synchronized wall time. Both use prebuilt metadata.

| Pattern | Features | Graph BF16 SIMT | Graph hybrid | Graph PyTorch CSR | Eager BF16 SIMT | Eager hybrid |
|---|---:|---:|---:|---:|---:|---:|
| Block | 64 | 15.40 | 11.09 | 22.95 | 59.93 | 51.55 |
| Block | 128 | 17.32 | 11.35 | 28.46 | 62.41 | 53.14 |
| Mixed | 64 | 19.79 | 15.31 | 24.58 | 63.93 | 92.63 |
| Mixed | 128 | 23.08 | 16.98 | 30.98 | 64.22 | 93.25 |
| Irregular | 64 | 15.96 | 15.62 | 26.20 | 60.00 | 60.80 |
| Irregular | 128 | 16.17 | 17.41 | 34.82 | 60.71 | 60.58 |

Graph latency fell 23–34% for block and mixed versus BF16 SIMT. Mixed eager latency rose 45% at both widths. Irregular results vary by width despite both Triton paths launching the same direct SIMT kernel. The hybrid plan used 258 KiB for block, 640.5 KiB for mixed and 512 KiB for irregular. SIMT uses 256 KiB of supplemental row IDs for block and irregular and about 384 KiB for mixed while reusing the existing CSR columns. Hybrid CPU planning and GPU transfer together took a median of 52–114 ms across these masks. CSV allocator peaks describe per-call eager allocations and exclude persistent metadata and CUDA Graph pools.

[Nsight Systems summaries](profile/) for 32 mixed width-128 calls show one Tensor Core tile kernel and one SIMT tail kernel per hybrid call, and one sampled-dot kernel per BF16 SIMT call. [SM86 PTX](tensor-core.txt) confirms the BF16 MMA instruction with FP32 accumulation. Kernel traces and PTX establish dispatch and lowering. Hardware utilization counters were not collected.

The CSVs record source commit `3ff43c1`. The subsequent commit `09f60a9` gives the all-sparse plan independent ownership of CPU column indices. This changes CPU preparation and preserves the GPU launch.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_hybrid_bench --phase "$phase" --out "results/local/sddmm-hybrid/run-$phase"
done
for mode in hybrid triton-edge-bf16 torch-csr; do
  nsys profile --trace=cuda --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "results/local/sddmm-hybrid/$mode" \
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_hybrid_bench --profile "$mode" --out "results/local/sddmm-hybrid/run-$mode"
done
```
