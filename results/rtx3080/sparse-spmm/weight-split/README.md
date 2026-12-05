# FP16 sparse weight decomposition on RTX 3080

[한국어](README.ko.md)

[Lu et al. (DAC 2026)](https://arxiv.org/abs/2607.08786v1) combine sparse tensor cores with compact slot-filling metadata and a residual path. Their single kernel uses Hopper WGMMA. This SM86 experiment implements the simpler **2:4 extraction plus CSR residual** baseline described in their related work and uses separate PyTorch launches. It isolates the cost of the residual before porting a compressed representation.

Each random weight is independently retained with probability 0.5. Per group of four, the structured path keeps the two largest absolute values. CSR holds the complete remainder in int32 indices and FP16 values. The benchmark checks disjoint support and exact reconstruction before executing SpMM. For the separate native 2:4 control, two positions per group are selected before forming the weight, so all methods in that control see the same structured matrix. The native 2:4 control uses just cuSPARSELt.

Fixed synthetic matrices are 1024² and 4096², with dense RHS widths 8, 32 and 128. CUDA Graph event times cover the public operation including both multiplies and their sum for the split path. Packing, compilation, graph creation and input preparation are outside timing. Each per-process result is the median of nine batches of 100 replays after 20 warmup replays. The table reports medians across three processes with different seeds. Methods run sequentially within a shape with the order reversed for seed 2.

Weight bytes count the representation required by the method, including metadata. Incremental eager peak counts PyTorch allocator bytes above live inputs and prepacked weights, including the output. Backend allocations outside PyTorch's allocator and graph-private allocations are outside that measurement. Both multiplies in the split path emit FP16 before the sum. All outputs are compared to FP64 matmul rounded to FP16. The CSVs record maximum absolute error and relative L2 error. The PyTorch FP16 reduced-precision matmul flag is disabled, and the CSR backend still shows larger observed error, so the script applies a separate CSR regression envelope.

RTX 3080 10 GiB, driver 610.88, PyTorch 2.14.1+cu126, cuSPARSELt 701, Nsight Systems 2025.5.2. Benchmark source commit `67c0847`.

```sh
for size in 1024 4096; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_split_bench --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for method in dense csr split structured; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda --sample=none -o "$method" \
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_split_bench --size 4096 --profile "$method"
  nsys stats --report cuda_gpu_kern_sum --format csv "$method.nsys-rep"
done
```

## Results

Times in µs. The full sweep is in the six seed CSVs.

| Weight | RHS | Dense | CSR | Split or native 2:4 |
|---|---:|---:|---:|---:|
| 1024² random | 32 | 9.37 | 62.21 | 32.97 |
| 1024² native 2:4 | 32 | 9.69 | 61.82 | 13.72 |
| 4096² random | 8 | 58.50 | 902.42 | 220.91 |
| 4096² random | 32 | 57.14 | 949.32 | 231.07 |
| 4096² random | 128 | 143.99 | 1455.68 | 315.24 |
| 4096² native 2:4 | 8 | 55.51 | 901.66 | 42.60 |
| 4096² native 2:4 | 32 | 55.17 | 950.82 | 45.00 |
| 4096² native 2:4 | 128 | 143.45 | 1460.93 | 51.91 |

For seed 1 at 4096², the random split needs 27.02 MiB of weight storage versus 32 MiB for dense. At RHS width 32 the split adds 2.25 MiB of eager PyTorch allocations versus 0.25 MiB for dense. Native 2:4 needs 18 MiB of weight storage. Native 2:4 wins all three widths at 4096² and is slower at 1024². The random split trails dense at every tested size and width.

In the 4096², RHS-32 Nsight captures, dense and native 2:4 each launch one kernel per call, full CSR launches four, and the random split launches six. The residual CSR kernel occupies 76.5% of the split path's summed CUDA kernel time, with a 191.35 µs median. The split's sparse tensor-core kernel takes 47.85 µs and the final add takes 2.47 µs. The residual kernel is the primary target for reducing split latency.

Across the sweep the maximum relative L2 errors were 0.000068 for dense, 0.001426 for CSR, 0.000384 for the split and 0.000049 for native 2:4. These synthetic measurements cover FP16 matrix multiplication on fixed inputs.

[Fused residual with compact column indices](fused-residual/)
