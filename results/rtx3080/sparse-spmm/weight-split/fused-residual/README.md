# Fused FP16 residual SpMM on RTX 3080

[한국어](README.ko.md)

The residual Triton kernel computes FP32 products and sums for a row and up to 32 RHS columns. It reads the existing FP16 cuSPARSELt output and updates it in place, eliminating the standalone residual output and the tensor add. The kernel expects a fresh output with unique addresses and no input aliases. The 16-bit variant supports up to 65,536 input columns. Both variants keep 32-bit row pointers and use 64-bit address arithmetic.

The benchmark compares the PyTorch split, fused int32, and fused uint16 using the same matrix, structured packing, and residual support. Fused int32 versus uint16 changes the column representation. PyTorch split versus fused also changes both the implementation of the residual multiply and the rounding sequence. Fused accumulates and adds the residual in FP32 to the already rounded FP16 structured result, then stores FP16.

The three seeds, workload, CUDA Graph methodology, and weight and allocator memory definitions match the [parent experiment](../). The benchmark asserts exact agreement between the fused column representations and checks each result against the same FP64 reference rounded to FP16. The focused test covers the highest unsigned 16-bit index, empty and tail tiles, strided operands, and graph replay with updated input. Source commit `2130395`.

```sh
python -m torch_gpu_optimization.sparse.weights.checks.sparse_weight_residual_test
for size in 1024 4096; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_split_bench --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for method in split split-i32 split-u16; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop \
    --trace=cuda --sample=none -o "$method" \
    python -m torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_split_bench --size 4096 --profile "$method"
  nsys stats --report cuda_gpu_kern_sum --format csv "$method.nsys-rep"
done
```

## Results

CUDA Graph latency in µs, median across three seeds.

| Weight | RHS | Dense | PyTorch split | Fused int32 | Fused uint16 |
|---|---:|---:|---:|---:|---:|
| 1024² | 8 | 9.55 | 36.63 | 21.24 | 21.39 |
| 1024² | 32 | 9.49 | 32.69 | 20.22 | 19.96 |
| 1024² | 128 | 13.46 | 38.71 | 27.83 | 27.75 |
| 4096² | 8 | 58.58 | 217.94 | 74.59 | 74.26 |
| 4096² | 32 | 57.02 | 231.10 | 92.62 | 91.18 |
| 4096² | 128 | 144.27 | 316.34 | 255.73 | 254.01 |

At 4096² (seed 1), weight storage is 32 MiB dense, 27.02 MiB for PyTorch split or fused int32, and 24.02 MiB for fused uint16. At RHS 128, incremental eager allocation drops from 3.50 MiB to 3.00 MiB; the dense baseline uses 1.00 MiB. At RHS 8 and 32 the measured incremental peak is unchanged because the structured call reaches the peak before the residual executes.

At 4096² and RHS 32, Nsight Systems records six launches for PyTorch split and two for both fused variants. The median of the cuSPARSE residual computation alone is 191.06 µs. The fused residual with its output update takes 50.56 µs at int32 and 48.90 µs at uint16. Both fused variants pass exact representation parity across the sweep. Maximum relative L2 error against the rounded FP64 reference is about 0.00035 for the fused paths and 0.00038 for PyTorch split. Dense remains fastest in all six random-matrix comparisons.

[Residual K and RHS tile tuning](tiles/)

[Packed residual entry loads](packed/)

[Guarded 32-bit dense operand offsets](offsets/)
