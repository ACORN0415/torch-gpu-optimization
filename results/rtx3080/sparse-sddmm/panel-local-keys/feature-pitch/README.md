# Row-pitched features for hybrid SDDMM

[한국어](README.ko.md)

`sampled_dot_hybrid` accepts PyTorch feature views with unit inner stride and non-overlapping rows. It uses each operand's actual row stride in the Tensor Core and SIMT kernels. The accumulation still uses the logical feature width. The Tensor Core loop can load full 32-feature blocks separately from the masked final block when both row strides are aligned. Key-grouped execution swaps the pitches with the operands. The operator reads row-pitched tensors directly.

## RTX 3080 results

BF16 inputs, FP32 outputs and the same compressed CSR-order SDDMM plan were used for each matrix. Pitched inputs were views of allocations whose row width was rounded up to a multiple of 16 elements, adding 15 BF16 elements per row at widths 257 and 513. The input views did not include the padding. The timing is the pooled median from three seeds, nine timing batches per seed, with two replays of a 16-call CUDA Graph per batch. Each layout column uses its fastest measured launch geometry.

Times are in µs. The first four columns start with contiguous features or already-pitched features as indicated. A query copy assumes the pitched key is ready. The last column starts with pitched features and copies both to preallocated contiguous buffers before SDDMM.

| Width | Mask | Contiguous | Already pitched | Copy query to pitch | Copy both to pitch | Copy both to contiguous |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 257 | bcsstk17 | 80.64 | 80.35 | 99.71 | 117.92 | 117.92 |
| 257 | p2p-Gnutella31 | 94.69 | 103.52 | 215.55 | 319.10 | 314.85 |
| 383 | ca-HepTh | 37.09 | 46.05 | 206.30 | 383.96 | 381.41 |
| 383 | email-Eu-core | 17.63 | 21.28 | 24.06 | 26.85 | 23.26 |
| 513 | panel-mixed | 45.37 | 40.29 | 55.65 | 83.74 | 90.24 |
| 513 | bcsstk17 | 140.29 | 140.90 | 176.35 | 225.73 | 223.42 |
| 513 | p2p-Gnutella31 | 215.07 | 219.23 | 431.78 | 632.06 | 632.00 |

Direct input from a pitched producer was faster than first copying both tensors to contiguous storage for all 12 tested width and mask pairs. At width 513 on p2p-Gnutella31 it cut latency by 65.3% and avoided 128,426,472 bytes (122.5 MiB) of preallocated contiguous staging buffers. That comparison starts with the same pitched inputs on both paths. With a contiguous source, copying to pitched storage inside each call was slower on all measured pairs. Already-pitched inputs occasionally improved compute time, including the width-513 synthetic mask, but direct pitched SDDMM was slower than direct contiguous SDDMM on most inputs. The operator uses the layout provided by its caller.

All 756 timed combinations passed an FP64 dot-product reference cast to FP32 and changed-input CUDA Graph replay. The maximum initial absolute error was 1.22e-4. The SIMT entries use atol=3e-5 and rtol=2e-5. Tensor Core entries at widths over 512 use atol=6e-5 with the same relative tolerance. Independent review exercised 60 CPU-interpreted Triton cases and checked mixed and grouped dispatch. [GPU checks](correctness.txt)

## Nsight Systems

Profiles replayed one call 32 times. At width 513 on p2p-Gnutella31, the pitched SIMT node was 210.42 µs. Copying both input tensors back to contiguous buffers produced 64 PyTorch copy nodes with a pooled median of 199.45 µs, followed by a 209.05 µs SIMT median. At the same width on panel-mixed, pitching changed the Tensor Core node from 23.12 to 16.51 µs and the SIMT node from 22.79 to 24.64 µs with E4 W1 and feature splitting in both paths. These node measurements were taken separately from the timing table. [Raw profiles](profile/)

Generated PTX for the pitched Tensor Core kernel used 8-byte asynchronous global-to-shared copies and 38 registers per thread, compared with 48 registers for the contiguous kernel. The pitched SIMT feature loads remained scalar. [Static PTX counts](profile/ptx-loads-k513-panel.csv)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `68ef42d`. See the [panel experiment](../README.md) and the [launch geometry sweep](../tail-geometry/) for the matrix fixtures.

```bash
export OMP_NUM_THREADS=2
for seed in 1 2 3; do
  for width in 257 513; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_pitch_bench --matrix-dir /path/to/matrices \
      --width "$width" --seed "$seed" --out "k$width-seed-$seed.csv"
  done
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_pitch_bench --matrix-dir /path/to/matrices \
    --width 383 --holdout --seed "$seed" --out "k383-holdout-seed-$seed.csv"
done
PYTHONPATH=src python results/rtx3080/sparse-sddmm/panel-local-keys/feature-pitch/check.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o k513-case3-pitched-padded-e4-w1 \
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_pitch_bench --matrix-dir /path/to/matrices \
    --width 513 --case 3 --profile pitched-padded-e4-w1
nsys stats --report cuda_gpu_kern_sum --format csv k513-case3-pitched-padded-e4-w1.nsys-rep
```

[Width 257](k257-seed-1.csv) · [Width 513](k513-seed-1.csv) · [Width 383 holdouts](k383-holdout-seed-1.csv)
