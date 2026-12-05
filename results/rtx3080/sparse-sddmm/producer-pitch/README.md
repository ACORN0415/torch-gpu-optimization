# GEMM and SpMM writing aligned features for SDDMM

[한국어](README.ko.md)

The two feature producers write preallocated FP16 or BF16 matrices. The SDDMM consumer reads these matrices with their actual row strides and writes FP32 values at the original CSR positions. The GEMM producer uses two PyTorch `torch.mm(..., out=...)` calls with independent input and weight matrices. The SpMM producer uses two prebound hybrid SpMM calls with the same square CSR pattern and independent edge weights and dense inputs. Each producer family is compared with itself.

- **Contiguous** writes and consumes tightly packed rows.
- **Direct pitch** writes the same logical features into views whose backing row size is rounded to 16 elements, then feeds those views directly to SDDMM.
- **Copy to pitch** writes tightly packed rows, copies each matrix to a preallocated aligned view and consumes those aligned views.

All routes use the same CSR plan, logical feature calculations and output allocation for a given condition. The benchmark tests SIMT edge/warp settings 4/1, 8/4 and 32/4. The 4/1 setting can use separate launches for Tensor Core tiles and SIMT tails. Reported comparisons use the fastest measured setting for each layout. CUDA Graph timing measures the entire chain including both producer calls and any copies, with 32 invocations per graph and nine interleaved timing rounds.

## Primary results

The table reports the median of four conditions per row, combining FP16/BF16 and two seeds. Each condition compares the best measured consumer geometry for each layout. [Primary samples](primary.csv)

| Matrix | Producer | Feature width | Contiguous (µs) | Direct pitch (µs) | Copy to pitch (µs) |
|---|---|---:|---:|---:|---:|
| bcsstk17 | GEMM | 79 | 82.64 | 77.56 | 92.14 |
| bcsstk17 | GEMM | 257 | 188.60 | 176.68 | 218.33 |
| bcsstk17 | SpMM | 257 | 260.90 | 262.91 | 288.38 |
| email-Eu-core | GEMM | 127 | 23.54 | 19.51 | 23.94 |
| wiki-Vote | GEMM | 257 | 136.18 | 144.21 | 175.75 |
| wiki-Vote | SpMM | 257 | 272.84 | 304.29 | 310.32 |

Direct pitch beat contiguous in 33 of 36 GEMM conditions (8.06% median reduction) and 23 of 36 SpMM conditions (2.14%). It beat building contiguous and then copying to pitch in all 72 primary conditions.

At width 257 on bcsstk17, the tightly packed feature pair occupies 11,281,272 bytes. The aligned pair occupies 11,939,712 bytes. The copy route needs both pairs, so generating directly into the pitched pair saves 11,281,272 bytes of allocated feature buffers versus copying. It uses 658,440 more bytes than the tight-only route.

## Holdout, storage and accuracy

The holdout uses three matrices and three widths per producer with BF16, a separate seed, a tile cutoff of 96 and GEMM reduction width 128. Direct pitch beat contiguous in 6 of 9 GEMM conditions and 3 of 9 SpMM conditions. It remained faster than adding a copy in all 18. SpMM at width 383 on ca-AstroPh and p2p-Gnutella31 was 26.9% and 24.0% slower with direct pitch, respectively. Width 128 already meets the alignment. [Holdout samples](heldout.csv)

The maximum sampled relative RMS difference against the FP64 dots of the contiguous producer was 4.67e-7. The maximum initial and replay error against each route's own FP64 reference, scaled by FP32 epsilon and the sum of product magnitudes, was 2.72. Warm calls reported zero additional PyTorch allocator peak bytes with fixed buffers in all 90 conditions. These are allocation deltas and exclude the preallocated features described above.

## Nsight Systems

The profiles ran 128 iterations on bcsstk17. Both directly produced layouts emitted zero copy kernels and zero memcpy activities. The explicit staging route emitted 256 PyTorch copy kernels, two per iteration. [Profile node counts](profile-node-counts.csv)

- **GEMM, BF16 width 257, E4 W1.** The traced PyTorch producer dispatched the same named CUTLASS GEMM kernel in both layouts, with medians of 56.37 µs for each contiguous producer and 55.82 µs for each pitched producer. The SDDMM Tensor Core median fell from 53.82 to 38.76 µs, while the SIMT median rose from 28.77 to 35.17 µs. The explicit staging path added two copy kernels with a pooled median of 19.33 µs. [Contiguous](gemm-contiguous-kernel.csv) · [Direct pitch](gemm-pitched-kernel.csv) · [Copy](gemm-copy-kernel.csv)
- **SpMM, BF16 width 79, E8 W4.** Each SpMM median rose from 30.92 to 31.78 µs with pitch. The fused SDDMM kernel fell from 55.43 to 37.73 µs. The staging path added two copy kernels with a pooled median of 7.11 µs. These profiles hold the consumer geometry fixed. [Contiguous](spmm-contiguous-kernel.csv) · [Direct pitch](spmm-pitched-kernel.csv) · [Copy](spmm-copy-kernel.csv)

## Reproduce

```bash
export PYTHONPATH="$PWD/src"
bench=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_producer_bench
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --widths 79 127 257 --seeds 17 83 --dtypes bf16 fp16 --minimum 64 --out primary.csv
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz} \
  --widths 17 128 383 --seeds 101 --dtypes bf16 --minimum 96 --reduction 128 --out heldout.csv
for producer in gemm spmm; do
  if [ "$producer" = gemm ]; then width=257; geometry=e4w1; else width=79; geometry=e8w4; fi
  for layout in contiguous pitched copy; do
    nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
      --cuda-graph-trace=node --sample=none -o "$producer-$layout" python -m "$bench" \
      --matrices "$matrix_dir/bcsstk17.tar.gz" --widths "$width" --dtypes bf16 --seeds 17 \
      --producers "$producer" --profile "$layout-$geometry"
    nsys stats --report cuda_gpu_kern_sum --format csv "$producer-$layout.nsys-rep"
  done
done
```

The recorded feature bytes include row padding. Copy-to-pitch also records the backing storage of its aligned staging pair. The incremental peak is measured with PyTorch's allocator after warmup and excludes common buffers, library allocations outside that allocator and CUDA Graph pools. Each layout uses the features it actually produced as the FP64 SDDMM reference, and the CSV separately records differences from the contiguous producer. After changing both inputs, the benchmark computes fresh reference values, poisons all feature and output buffers and replays the graph. [Environment and input hashes](environment.txt)

[Batched and packed Q/K projections](qk-projection/README.md)
