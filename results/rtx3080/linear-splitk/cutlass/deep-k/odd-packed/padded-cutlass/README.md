# Prepared Triton versus padded CUTLASS on odd-stride GEMMs

[한국어](README.ko.md)

This comparison makes the same four logical GEMMs executable in the pinned CUTLASS kernels by zero-padding N to a multiple of eight and K to a multiple of eight or 32. The CUTLASS plan reuses fixed padded weights. Each replay copies the live activation into the padded activation buffer. The view path returns the logical prefix of the physical output, and the compact path copies that prefix into the same contiguous output storage used by Triton and PyTorch. Triton reads the live activation in its original layout and reuses aligned weights with the original logical dimensions.

## RTX 3080 results

Times are in µs. Each entry uses the pooled median of 21 batches, each averaging 50 graph replays, across three seeded processes. CUTLASS columns select the fastest measured method for each output contract. The native sweep used CUTLASS v3.8.0 with 64×64×32 and 128×128×32 tiles, the basic and automatic Stream-K plans, and parallel Split-K with 4 to 128 splits.

| M × N × K | PyTorch | Triton unpacked | Triton prepared | CUTLASS output view | CUTLASS contiguous output |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 × 255 × 32,771 | 32.60 | 32.05 | 37.62 | 34.92 | 36.43 |
| 1 × 191 × 65,539 | 43.52 | 48.66 | 41.39 | 47.45 | 48.35 |
| 5 × 513 × 24,579 | 60.68 | 47.78 | 41.76 | 50.32 | 51.96 |
| 12 × 1,025 × 12,291 | 45.88 | 49.87 | 42.00 | 46.32 | 48.09 |

Prepared Triton was 9.3–17.0% faster than the fastest CUTLASS output view on three shapes and 12.6–19.6% faster than the fastest contiguous-output CUTLASS on those shapes. On 3 × 255 × 32,771, the prepared Triton process medians were 29.55, 37.64 and 39.08 µs. The unpacked Triton control was fastest at 32.05 µs pooled. The fastest CUTLASS plans used 64×64 tiles and 32, 32, 16 and 8 splits respectively.


| M × N × K | Triton preparation, µs | Best compact CUTLASS preparation, µs |
| --- | ---: | ---: |
| 3 × 255 × 32,771 | 165.80 | 420.39 |
| 1 × 191 × 65,539 | 188.31 | 391.08 |
| 5 × 513 × 24,579 | 191.63 | 398.50 |
| 12 × 1,025 × 12,291 | 194.34 | 417.40 |

Preparation includes visible staging allocation and weight packing, native plan initialization or Triton binding creation, and a GPU synchronization. The measurement alternates the two implementations after three warmups, with 21 timings per configuration. Inputs and the caller's contiguous output are preallocated. Compilation, graph capture and teardown are outside this measurement. Staging bytes include CUTLASS activation, weight and intermediate output, or Triton's aligned weight. The separate workspace column counts native plan workspace or Triton partials. PyTorch internal workspace was unmeasured.

All methods used FP16 inputs and output with FP32 accumulation. All 804 combinations passed initial and changed-input graph replay comparisons with an FP64 reference rounded to FP16, using `atol=0.125, rtol=0.002`. The CUTLASS activation prefix and logical staging output were overwritten with NaNs before each check to verify that each replay refreshes its buffers.

## Nsight Systems

Each trace follows 32 replays of one captured graph. At 5 × 513 × 24,579, Triton had two nodes with median durations of 39.36 and 1.63 µs. Compact CUTLASS had a 48.13 µs GEMM node, a 3.33 µs reduction node, and two copy nodes per replay. Nsight groups the two copy nodes under the same kernel name and reports a combined distribution with a 2.38 µs median. At 3 × 255 × 32,771, the prepared Triton partial node took 26.85 µs for seed 1 and 26.99 µs for seed 3 in isolated capture. The isolated traces did not reproduce the timing spread seen in the interleaved sweep. Benchmark timing code was `7c6df15` and the graph profiling option was added in `07c5cad`. [Profiles](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, CUDA compiler 12.6.85, CUTLASS v3.8.0, benchmark source `7c6df15`. [Native library build](../../README.md#reproduce)

```bash
mkdir -p /tmp/odd-cutlass-results
for seed in 1 2 3; do
  OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench \
    --library /tmp/cutlass-linear.so --seed "$seed" --out "/tmp/odd-cutlass-results/seed-$seed.csv"
done
PYTHONPATH=src OMP_NUM_THREADS=2 python \
  results/rtx3080/linear-splitk/cutlass/deep-k/odd-packed/padded-cutlass/setup_cost.py \
  --library /tmp/cutlass-linear.so --results /tmp/odd-cutlass-results > /tmp/odd-cutlass-results/setup.csv
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv) · [Preparation timings](setup.csv)

[Weight pitch and predecessor analysis](pitch-stability/)

[CUTLASS source and matched Triton split-boundary test](source-comparison/)
