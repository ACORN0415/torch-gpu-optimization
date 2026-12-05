# CUTLASS vs Triton on small-M, deep-K FP16 GEMM

[한국어](README.ko.md)

On the RTX 3080, the fastest tested deterministic Triton Split-K was 1.8–15.2% faster than the fastest tested CUTLASS configuration across five aligned shapes. PyTorch remained fastest at 1 × 64 × 131,072. At that shape CUTLASS also beat Triton in the direct Stream-K comparison.

CUDA Graph replay in µs, pooled median across three seeds and seven batches of 50 replays per seed. The table selects the lowest pooled median within each group of methods.

| M × N × K | PyTorch | Triton Split-K | CUTLASS Split-K | Triton Stream-K | CUTLASS Stream-K |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 64 × 131,072 | 29.57 | 31.01 (128) | 36.57 (64) | 48.70 | 42.41 |
| 1 × 192 × 65,536 | 43.54 | 42.00 (128) | 46.33 (32) | 43.68 | 51.38 |
| 4 × 384 × 32,768 | 42.58 | 41.76 (64) | 46.18 (16) | 44.28 | 50.22 |
| 16 × 1,536 × 16,384 | 87.43 | 78.89 (8) | 80.30 (8) | 81.20 | 94.00 |
| 16 × 2,048 × 4,096 | 39.53 | 30.76 (8) | 32.01 (4) | 30.82 | 34.39 |

Parentheses give fixed split counts. Both implementations tested 4, 8, 16, 32, 64 and 128 splits. CUTLASS used 64×64×32 and 128×128×32 tile families with basic GEMM, parallel Split-K and automatic Stream-K. Triton also tested unsplit GEMM and Stream-K with 68 or 136 workers and both compact and padded scratch. The fastest CUTLASS result for every shape used Split-K with the 64×64 tile. Unsplit results are in the CSVs.

The winning Triton Split-K configurations used the same or more workspace than the winning CUTLASS configurations. At 1 × 64 × 131,072, Triton Split-K used 32 KiB and CUTLASS Split-K used 16 KiB. At 16 × 1,536 × 16,384, both used 768 KiB. At 1 × 192 × 65,536, 136-worker Triton Stream-K used 68 KiB with compact scratch versus 1,088 KiB padded and 2,112.38 KiB for CUTLASS Stream-K. Its compact and padded graph times were 43.84 and 43.68 µs.

All paths used the same FP16 operands and preallocated output with FP32 accumulation. All 435 seed–shape–method combinations passed a full elementwise comparison to an FP64 result rounded to FP16 and repeated the check after negating the input and replaying the graph. The tolerance was `atol=0.125, rtol=0.002`, and the largest absolute difference in the initial checks was 0.5. Timing excludes compilation, CUTLASS plan creation, and allocator calls during capture.

The earlier medium and large M cases include shapes where CUTLASS was faster. This comparison covers two CUTLASS tile families, FP16, aligned inputs, and one GPU. [Earlier comparison](../) · [Earlier deep-K shapes with odd strides](../../balanced-stream-work/deep-k/)

## Nsight Systems

For 1 × 64 × 131,072, the median partial and reduction kernel durations were 27.41 and 2.85 µs for Triton Split-K, and 31.57 and 5.47 µs for CUTLASS Split-K. Triton Stream-K took 29.39 µs to produce partials and 21.11 µs to reduce them. CUTLASS Stream-K ran a single kernel with a 44.26 µs median. At 16 × 1,536 × 16,384, the two Split-K kernels took 76.31 and 2.30 µs for Triton and 77.35 and 2.72 µs for CUTLASS. Each trace captured 32 eager calls, separately from the graph benchmarks. [Profiles](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, CUDA compiler 12.6.85, kernel and benchmark source `2eb4973`. The native baseline uses CUTLASS v3.8.0 at `afa1772203677c5118fcd82537a9c8fefbcc7008`.

```bash
nvcc -std=c++17 -O3 -arch=sm_86 --expt-relaxed-constexpr -Xcompiler=-fPIC \
  -shared -I/path/to/cutlass/include src/torch_gpu_optimization/linear/native/cutlass_linear_compare.cu -o /tmp/cutlass-linear.so
for seed in 1 2 3; do
  OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench --deep-k \
    --library /tmp/cutlass-linear.so --seed "$seed" --out "/tmp/deep-k-seed-$seed.csv"
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --sample=none -o /tmp/deep-k-profile python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench --deep-k \
  --library /tmp/cutlass-linear.so --case 0 --profile triton-deep-split-128
nsys stats --report cuda_gpu_kern_sum --format csv /tmp/deep-k-profile.nsys-rep
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv)

[Narrow output tiles with matching wide K64 controls](narrow-tiles/)

[Shape-based Split-K selection on new inputs](shape-policy/)

[Prepared Split-K and weight packing for odd strides](odd-packed/)

[Producer warp count in FP16 and BF16](producer-warps/)

[Producer pipeline depth and paired K alignment study](pipeline-depth/)

[Reduction block size for small outputs](reduction-block/)
