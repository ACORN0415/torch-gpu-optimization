# Direct pitched GEMM output between linear layers

[한국어](README.ko.md)

The standalone Split-K GEMM accepts padded output views with unit inner stride and non-overlapping rows. A single split writes directly to the destination row stride. More than one split keeps the original contiguous FP32 scratch and scatters the reduced result into the requested row stride. The logical output and FP16 rounding boundary between the two multiplications are preserved. Alias checks reject outputs that share backing storage with either input.

The benchmark runs two chained FP16 linears with prepacked weights and preallocated buffers. The copy path produces a contiguous intermediate and copies it into a pitched buffer before the consumer. The direct path produces the same pitched intermediate in place. A contiguous control feeds the unpadded intermediate to the consumer. Consumer split count is one; producer split counts are one and four. Both layers use full-K tail isolation, a row group of four and tile dimensions 32×64×32 for M=65 and 64×64×32 for M=129. Tests verify identical direct and copy outputs, NaN padding guards, and changed-input replay. Focused checks cover BF16, nonzero offsets, empty dimensions, and validation of aliases and inner strides.

Reported intermediate bytes count just the backing activation buffers required by each workflow. They exclude Split-K scratch, weights, and CUDA Graph allocations, and do not reflect the benchmark process peak, since the benchmark retains all control buffers. Each Graph median is based on nine interleaved batches of 50 replays in each of three independent seeded processes. RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `2c50c8b`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --seed "$seed" --out "seed-$seed.csv"
done
for splits in 1 4; do
  for mode in copy direct; do
    nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o "$mode-$splits" python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --profile "$mode" --profile-splits "$splits"
  done
done
```

## Results

CUDA Graph latencies in µs.

| M, K → H → N | Producer splits | Contiguous | Copy | Direct | Copy intermediate bytes | Direct intermediate bytes |
|---|---:|---:|---:|---:|---:|---:|
| 65, 257 → 1025 → 2049 | 1 | 30.02 | 24.60 | 23.53 | 283010 | 149760 |
| 65, 257 → 1025 → 2049 | 4 | 33.08 | 27.28 | 25.35 | 283010 | 149760 |
| 129, 513 → 2049 → 4096 | 1 | 104.28 | 86.36 | 84.93 | 1090050 | 561408 |
| 129, 513 → 2049 → 4096 | 4 | 105.14 | 85.22 | 82.76 | 1090050 | 561408 |

Nsight records three launches per copied chain and two per direct chain at one producer split. With four producer splits, the copied chain uses four launches and the direct chain uses three. The direct store or direct reduction removes exactly the intermediate copy kernel from these captures. At M=129 and four producer splits the Graph median falls from 85.22 to 82.76 µs and required intermediate backing falls from 1,090,050 to 561,408 bytes.

[Fuse GELU into direct pitched output](gelu/)

[Fuse the residual into the consumer GEMM](residual/)

[Bias, GELU and residual in a complete linear block](bias-mlp/)
