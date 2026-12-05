# CUTLASS SIMT and Triton packed IEEE linear on RTX 3080

[한국어](README.ko.md)

Both producers read the same FP32 activations and packed FP16 or BF16 weights. Both convert weights to FP32 in registers, use FP32 FMA and store FP32 partials in the same split-major layout. The CUTLASS v3.8.0 bridge instantiates an SM80 SIMT 16×64×8 thread-block kernel compiled for SM86. It writes partials with the explicit K span used by Triton. Both sides run the same Triton reducer in ascending split order. The comparison measures a pinned CUTLASS tile. [CUTLASS split-K producer](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/kernel/gemm_splitk_parallel.h) · [CUTLASS device wrapper](https://github.com/NVIDIA/cutlass/blob/v3.8.0/include/cutlass/gemm/device/gemm_splitk_parallel.h)

The benchmark checks sampled output columns against independent FP64 dots and counts bit differences in all outputs and all exposed partials. It also checks changed-input CUDA Graph replay. The bitwise results apply to these measured configurations and software versions. Independent disassembly identified FP32 FFMA and no Tensor Core MMA in the three compiled native weight-type paths. Packing is done before timing and the shared producer scratch is recorded per method.

The revised SM86 packed low-precision policy uses wider output tiles for larger widths and a narrower, two-warp tile for small widths. It selects a 16-feature K tile for deep workloads above batch 16 and preserves the previous tail behavior when a 16-feature block already ends exactly at K. The order of the explicit 512-element partitions and final reduction is unchanged.

## RTX 3080 results

The base sweep had 48 conditions. The held-out sweep had 42, an independent repeat added 12 and the two edge cases covered K=1 and a full 16-element tail. Across all 104 conditions, the benchmark recorded zero bit differences in packed IEEE outputs, changed-input replays, and the exposed partials. Peak PyTorch allocation is outside this microbenchmark. Both producers use equal explicit split scratch for each matched pair.

| Comparison session | Graph wins versus CUTLASS | Median paired Graph reduction |
| --- | ---: | ---: |
| Base sweep | 48/48 | 19.68% |
| Held-out | 36/42 | 4.53% |
| Repeat | 12/12 | 9.37% |

Compared with the fixed packed Triton 32-column, K16, four-warp tile, the new policy reduced Graph time by a median **35.73%**, **37.01%** and **42.46%** in those sessions. For N=K=4,096, the base sweep's batch-8 medians were **90.22→56.50 µs** for Triton and **58.54 µs** for CUTLASS. At batch 32, the corresponding values were **179.31→95.95 µs** and **113.95 µs**. CUTLASS won all six held-out 12×6,145×3,073 conditions, with pooled medians of **73.25 µs** for CUTLASS and **87.71 µs** for Triton.

At BF16 batch 32 and N=K=4,096, 32 Nsight Systems Graph calls per method gave median producer times of **170.924, 90.760 and 108.459 µs** for the fixed Triton tile, new policy and CUTLASS respectively. The reducer was the same kernel for all three. [Paired results](summary.csv) · [Held-out measurements](heldout.csv) · [Nsight kernel summaries](profile/) · [GPU correctness](correctness.txt)

[Boundary-shape comparison and profiles](edge-geometry/README.md)

## Reproduce

From the repository root with the [source environment](../../../../README.md#repository-layout) and a CUDA toolkit:

```bash
git clone --branch v3.8.0 https://github.com/NVIDIA/cutlass.git results/local/cutlass-3.8
test "$(git -C results/local/cutlass-3.8 rev-parse HEAD)" = afa1772203677c5118fcd82537a9c8fefbcc7008
nvcc -std=c++17 -O3 -arch=sm_86 --shared -Xcompiler -fPIC -Iresults/local/cutlass-3.8/include \
  src/torch_gpu_optimization/linear/native/cutlass_ieee_partials.cu \
  -o results/local/cutlass_ieee_partials.so
module=torch_gpu_optimization.linear.benchmarks.linear_ieee_cutlass_bench
python -m "$module" --library results/local/cutlass_ieee_partials.so --out train.csv
python -m "$module" --library results/local/cutlass_ieee_partials.so \
  --shapes 1x8192x4096 4x3073x2049 7x4096x3073 12x6145x3073 16x8192x2048 24x4096x4096 64x2048x2048 \
  --order-seed 203 --out heldout.csv
python -m "$module" --library results/local/cutlass_ieee_partials.so --shapes 8x4096x4096 32x4096x4096 \
  --order-seed 719 --out repeat.csv
```

For a profile, use `--shapes 8x4096x4096 --dtypes bf16 --seeds 1 --profile cutlass-simt` in place of CSV output. Use the CUDA profiler API capture range and CUDA Graph node tracing. The other profiled methods are `triton-policy` and `triton-32x16-w4`.
