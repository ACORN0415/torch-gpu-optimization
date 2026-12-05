# Odd-K operand packing with changing activations

**English** · [한국어](README.ko.md)

`pack_linear_rows` returns a CUDA FP16/BF16 row view with 256-byte alignment by default. It returns the original tensor when aligned or empty and otherwise copies only its logical elements into padded storage. The GEMV packing wrapper uses the same helper with its existing 128-byte alignment.

We compare odd-K FP16 GEMM using one split, row group 4, column tile 64, full-K tail isolation and a reused output. Row tile sizes are 32 for M=65 and 64 for M=129. The original, both-packed and activation-copy methods use K tile 32. The cached-weight and per-use weight-pack methods use K tile 128 for M=65 and 64 for M=129; `original-weight-tile` controls for exactly that tile size. PyTorch uses `torch.mm` and chooses its own kernel.

- Cached weight amortizes prepacking and uses the original activation each call.
- Cached both expects an activation already in aligned storage. The test updates that tensor explicitly before replay.
- Copy input uses preallocated aligned scratch, and copies the changing activation on every replay.
- Pack weight captures a weight copy before each GEMM. The allocation itself is handled by the CUDA Graph pool at capture. A separate synchronized wall measurement includes the actual eager weight allocation and copy.

The CSVs record per-layout storage and the median of nine interleaved batches of 50 replays for each of three independent seeds. Outputs are checked against FP64 rounded to FP16 before capture and after mutating the activation. Nsight Systems profiles the M=65 case. RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `e9e5c2e`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_pack_bench --seed "$seed" --out "seed-$seed.csv"
done
for mode in cached-both copy-input pack-weight; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode" python -m torch_gpu_optimization.linear.benchmarks.linear_gemm_pack_bench --profile "$mode"
done
```

## Results

Medians across three independent processes, in µs.

| M × N × K | Original K-32 | Same weight tile | Cached weight | Cached both | Copy activation | Pack weight every replay | PyTorch | Eager weight setup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 65 × 2049 × 1025 | 27.67 | 62.75 | 23.67 | 16.46 | 20.05 | 37.89 | 39.53 | 69.64 |
| 129 × 4096 × 2049 | 93.82 | 122.51 | 78.81 | 62.16 | 64.98 | 129.90 | 159.03 | 122.22 |

A changing activation with the copy included is faster than the measured original K-32 control on both shapes. At M=65, Nsight records a median of 3.23 µs for the copy kernel and 14.75 µs for the following GEMM. Repacking weights on each replay is slower than the original K-32 control on both shapes. At M=65, its Nsight capture shows a 15.49 µs copy and 22.11 µs GEMM. The eager setup measurement and graph per-inference times use different timing scopes and are reported separately.
