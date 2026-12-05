# Residual addition in standalone GEMM and Split-K reduction

[한국어](README.ko.md)

The output epilogue can add a residual with its own physical row stride. It rounds the linear result or the activated result to the output dtype before addition, then stores the final sum. Split-K applies the residual only after combining all partials. The output cannot alias the residual. Empty K produces the same result as adding the residual to a zero linear output.

The FP16 benchmark runs two linear layers with an identical fused-GELU, pitched intermediate and prepacked weights. The producer uses one split. The consumer uses one or four splits and has contiguous residual and output tensors in this benchmark. The separate control invokes `torch.add` into the same output after the consumer. In the CSV, `copy` is that separate add and `direct` is the fused residual. Both paths require the same intermediate backing storage. Timings use nine interleaved batches of 50 Graph replays in each of three independently seeded processes. Exact output checks are repeated after changing the input. Focused tests separately cover FP16/BF16, unequal padded residual and output strides, zero K, and combination with either GELU form.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `f1c4885`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --residual --seed "$seed" --out "seed-$seed.csv"
done
for splits in 1 4; do
  for mode in copy direct; do
    nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
      -o "$mode-$splits" python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_output_pitch_bench --residual --profile "$mode" --profile-splits "$splits"
  done
done
```

## Results

CUDA Graph latencies in µs, medians across three processes.

| Rows | Consumer splits | Separate residual | Fused residual |
|---|---:|---:|---:|
| 65 | 1 | 25.09 | 24.08 |
| 65 | 4 | 26.89 | 25.76 |
| 129 | 1 | 88.56 | 84.89 |
| 129 | 4 | 103.28 | 93.61 |

At 65 rows, Nsight shows the standalone elementwise add is removed. Launch counts change from three to two for one consumer split and from four to three for four splits. The GEMM launch count and intermediate backing memory remain the same.
