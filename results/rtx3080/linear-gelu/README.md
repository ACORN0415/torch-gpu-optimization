# RTX 3080 Linear + bias + GELU

A forward-only Triton prototype accumulates GEMM in FP32, adds bias, rounds to the activation dtype, and evaluates GELU before the output store. The benchmark also tests an FP32 reduction GEMV for one row. PyTorch eager is `F.gelu(F.linear(a, weight, bias))`. The compilation controls include dynamic and fixed shapes and fixed-shape `max-autotune-no-cudagraphs`. Timings exclude compilation and autotuning. The RTX 3080 used driver 610.88, PyTorch 2.14.1+cu126, and Triton 3.8.0.

## Measured candidates

The synthetic sweep covers M=1, 8, 32, 128, and (K,N)=(512,2048), (1024,4096), (4096,4096). CUDA Graph samples use CUDA events around replay batches. Eager wall time includes Python submission and output allocation. Measured warm latencies on the shared GPU vary between processes.

- With fixed-shape autotune, FP16 M=32, K=512, N=2,048 and the Triton 128-column/64-K tile improved graph latency in all three processes. The across-process medians were 15.97 µs for compiled and 12.03 µs for Triton. The median paired improvement was 16.3%. The same Triton variant did not beat PyTorch eager on median wall time.
- At M=8 or 32, K=1,024, N=4,096, several configurations beat regular fixed-shape compilation. The advantage did not recur against autotuned compilation across processes. The tested Triton tiles regressed on graph latency at M=128 compared with regular fixed-shape compilation.
- The separate single-row GEMV candidate improved graph latency in two of three FP16 autotuned comparisons at each tested width. The BF16 result depended on width. No generic runtime selector is added.

For FP16 K=1,024, N=4,096 and M=1, 8, or 32, the isolated profiler recorded two GPU kernels in eager and one in both autotuned compilation and the Triton prototype. Extra peak allocated bytes at M=32 were 524,288 in eager and 262,144 in both compiled and Triton execution, equal to the final output size for the fused paths. This is allocator peak, measured after warmup, rather than GPU hardware traffic.

The correctness checks cover FP16 and BF16, odd or empty dimensions, erf GELU and tanh GELU, and output comparison with PyTorch eager in every timed case.

Run `python -m torch_gpu_optimization.linear.benchmarks.linear_gelu_bench --out <directory>` for the initial sweep. Reproduce the focused autotuned cases with `--static-compile --compile-mode max-autotune-no-cudagraphs --batches 8 32 --widths 512 1024`. Use `--audit` for the isolated profile.

[Autotune run 1](autotune/latency.csv) · [Run 2](autotune-2/latency.csv) · [Run 3](autotune-3/latency.csv) · [Kernel and allocator audit](audit/audit.json)
