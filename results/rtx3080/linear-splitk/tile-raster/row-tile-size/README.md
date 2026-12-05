# GEMM row tile size and traversal on RTX 3080

**English** · [한국어](README.ko.md)

The deterministic linear kernel supports output tiles with 16, 32 or 64 rows. Column tiles remain 64 wide, K tiles remain 32 deep, and each program uses four warps. The experiment crosses row tile sizes with traversal groups 1, 4 and 8 and split counts 1 and 4. The Split-K workspace still uses the logical output shape and split count. The default remains the 16-row tile.

The sweep compares the same FP16 tensors, CUDA Graph replay and reused output across methods. PyTorch uses `torch.mm` with its own dispatch and no custom split argument. Each seed runs seven interleaved batches of 50 replays. Outputs are checked against rounded FP64, and each captured graph is checked again after changing the input. Focused FP16 and BF16 tests cover odd dimensions and empty inputs.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `8896a6e`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --tile-sweep --seed "$seed" --out "seed-$seed.csv"
done
for spec in 16:8 64:4; do
  m=${spec%:*}
  g=${spec#*:}
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "m$m-g$g" python -m torch_gpu_optimization.linear.benchmarks.linear_raster_bench --profile "$g" --profile-tile-m "$m"
done
```

## Results

Median CUDA Graph latency across three independent processes in µs. Each tile-size column uses the fastest group among 1, 4, and 8 by measured median. Raw CSVs contain every setting.

| M × N × K | Splits | 16 rows | 32 rows | 64 rows | PyTorch |
|---|---:|---:|---:|---:|---:|
| 65 × 2049 × 1025 | 1 | 30.64 | 28.69 | 31.83 | 39.49 |
| 65 × 2049 × 1025 | 4 | 27.55 | 24.43 | 29.10 | 35.68 |
| 129 × 4096 × 2048 | 1 | 88.35 | 64.51 | 63.63 | 81.67 |
| 129 × 4096 × 2048 | 4 | 104.86 | 79.13 | 78.97 | 82.39 |
| 512 × 4096 × 4096 | 1 | 673.34 | 451.69 | 322.38 | 321.84 |
| 512 × 4096 × 4096 | 4 | 725.95 | 478.94 | 375.07 | 319.10 |
| 1024 × 2048 × 1024 | 1 | 161.10 | 109.81 | 83.27 | 82.72 |
| 1024 × 2048 × 1024 | 4 | 230.65 | 168.18 | 146.29 | 83.25 |

At 512 × 4096 × 4096, the one-split 64-row group-4 path reaches 322.38 µs, close to the 321.84 µs PyTorch result. At 129 × 4096 × 2048, 64 rows with group 4 reaches 63.63 µs. At 65 × 2049 × 1025, the best measured configuration uses 32 rows and four splits. The larger row tile is selectable.

[Software pipeline depth sweep](pipeline-stages/)

[Reduction tile depth sweep](reduction-tile-size/)
