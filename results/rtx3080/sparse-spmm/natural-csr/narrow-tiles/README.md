# Narrow natural CSR SpMM tiles on RTX 3080

[한국어](README.ko.md) · [Natural CSR SpMM](../README.md)

In this comparison, `natural_csr_spmm` selects an eight-column tile on SM86 for widths 1–8 when both inputs use FP16 or both use BF16. The tile uses two warps at widths 1–7 and one warp at width 8. It keeps four adjacent rows per CTA, the eight-entry reduction tile, and the original FP32 accumulation. The prior geometry used 16 output columns and two warps for all widths up to 16. Widths from 9 upward, other architectures, and other input dtype pairs retain their existing tiles. Both paths use the original CSR and output buffers without any intermediate workspace.

[The exact-width follow-up](exact-width/README.md) further tunes widths 1–4.

## RTX 3080 measurements

The final sweep uses five sparse matrix patterns, including two new SNAP fixtures, matching FP16 or BF16 inputs, the same preallocated FP32 output, and two fixed seeds. Its 160 conditions include width 6, which was missing from the exploratory sweep, and control widths 9 and 16. The prior tile control calls the old kernel geometry on the same data. Graph measurements compare GPU execution. The prior eager control skips public argument validation, so these measurements do not isolate application-level Eager speedup.

| CUDA Graph group | New tile faster than prior tile | Median reduction |
|---|---:|---:|
| Widths 1, 3, 4, 6, 7 and 8 | 120/120 | 23.94% |
| Width 6 | 20/20 | 24.15% |
| Width 8 | 20/20 | 34.76% |
| Unchanged widths 9 and 16 | 17/40 | 0.00% |

At width 8, p2p-Gnutella08 changed from **7.32 to 4.78 µs**, close to the faster cuSPARSE control at **4.69 µs**. The cage12 case dropped from **136.48 to 68.70 µs**, while email-Eu-core moved from **15.48 to 15.22 µs**. Across the 120 eligible conditions, the new tile beat the faster of the direct CSR controls in 71 and the faster cuSPARSE control in eight. It is a tuning step within the opt-in natural path, with the same zero explicit workspace. All 160 matched cases passed independent FP64 and changed-input Graph validation. Across all methods the maximum absolute error was **1.48e−5**. A separate 72-case correctness suite tested FP32, FP16 and BF16, in-place CSR mutation, high unsigned column IDs and a flattened grid.

Nsight Systems confirmed one kernel per call for all 32 BF16 replays per method. Kernel medians were **8.609→5.616 µs** (Gnutella08, width 8), **124.131→79.079 µs** (AstroPh, width 6), and **147.881→73.891 µs** (cage12, width 8). At width 8, both profiled grids kept the same dimensions while the thread-block width fell from 64 to 32 threads. [Launch geometry](profile/launch.csv)

[Paired CSV](narrow-production.csv) · [Manifest](narrow-production.json) · [Correctness](correctness.txt) · [Nsight](profile/)

## Reproduce

Use the [natural CSR benchmark environment](../README.md#reproduce). Set `matrices` to a directory with the original compressed fixtures. The two new inputs come from SNAP. [Gnutella08](https://snap.stanford.edu/data/p2p-Gnutella08.html) · [AstroPh](https://snap.stanford.edu/data/ca-AstroPh.html)

```bash
module=torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_natural_bench
python -m torch_gpu_optimization.sparse.spmm.checks.sparse_spmm_natural_check
python -m "$module" --matrices "$matrices/p2p-Gnutella08.txt.gz" "$matrices/ca-AstroPh.txt.gz" \
  "$matrices/email-Eu-core.txt.gz" "$matrices/cage12.tar.gz" "$matrices/wiki-Vote.txt.gz" \
  --widths 1 3 4 6 7 8 9 16 --seeds 137 211 --compare-narrow --calls 48 --order-seed 799 \
  --out narrow-production.csv
```

For Nsight Systems, use `--matrices FILE --widths N --dtypes bf16 --seeds 137 --profile natural` with CUDA profiler API capture and CUDA Graph node tracing. Replace `natural` with `natural-prior` for the original tile.
