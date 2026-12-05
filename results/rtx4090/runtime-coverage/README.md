# RTX 4090 linear and sparse runtime validation

Measured on 2026-12-05 on one GeForce RTX 4090 (Ada SM89, 24 GiB), Linux, driver 560.28.03, Python 3.10.12, PyTorch 2.14.1+cu126, and Triton 3.8.0. The benchmark source is `0f9513f322268ffae884bf53748f8187cba5f8dc`. Sparse attention also used NumPy 2.2.6 and SciPy 1.15.3. The GPU shared desktop and CUDA workloads. Device-wide utilization sampled every two seconds ranged from 5% to 54%. [Linear and sparse telemetry](telemetry.csv) · [Attention and profile telemetry](supplement-telemetry.csv) · [Command status](status.csv)

Each workload used three fresh processes with the repository's synthetic inputs. Times are pooled medians in µs unless stated otherwise. For biased MLP, each seed contributes its median of nine batches per method. Graph timings use CUDA events. Eager timings use synchronized wall time. Packing and plan preparation are outside steady-state replay. Archived RTX 3080 runs used a separate machine and driver.

## Biased FP16 MLP

This compares two prepacked Triton linears with fused bias, GELU and residual against PyTorch `addmm` with separate GELU and residual operations. The fused path also writes a pitched intermediate. The table compares complete workflows. [Raw timings and errors](bias-mlp/) · [RTX 3080 experiment](../../rtx3080/linear-splitk/tile-raster/row-tile-size/reduction-tile-size/pitched-operands/direct-output/bias-mlp/)

| Rows × input × hidden | Triton splits | PyTorch Graph | Triton Graph |
|---|---:|---:|---:|
| 65 × 513 × 2049 | 1 | 19.67 | 19.00 |
| 65 × 513 × 2049 | 4 | 19.68 | 12.88 |
| 129 × 1025 × 4097 | 1 | 86.87 | 56.36 |
| 129 × 1025 × 4097 | 4 | 95.50 | 41.23 |

Both workflows passed checks against the FP64-based reference before capture and after changing the input. The largest absolute replay error was 0.015625. Nsight Systems 2024.4.2 captured 32 calls at 65 rows and recorded 5 CUDA kernels per PyTorch call, 2 per single-split Triton call, and 4 per four-split call. [Kernel summaries](bias-mlp/profile/)

## Dense and sparse operators

| Workload | Baseline → project path | Graph µs | Eager µs |
|---|---|---:|---:|
| FP16 linear, M=16, N=2048, K=4096 | PyTorch linear → Triton 8-way Split-K | 14.61 → 8.14 | 15.68 → 29.81 |
| BF16 linear, same shape | PyTorch linear → Triton 8-way Split-K | 19.03 → 8.27 | 20.35 → 38.37 |
| INT8 linear, M=512, N=13824, K=4608 | PyTorch INT8 → fused Triton 64×128×64 | 326.49 → 173.98 | 333.12 → 178.80 |
| BF16 residual RMSNorm, 16 × 4096 | Compiled PyTorch → prepared Triton | 2.12 → 2.13 | 29.67 → 9.28 |
| FP32 CSR SpMM, skewed, width 128 | PyTorch CSR → Triton hybrid | 18.51 → 15.45 | 20.84 → 23.37 |
| FP32 SDDMM, skewed, 128 features | PyTorch CSR sampled addmm → Triton per-edge | 31.64 → 13.09 | 36.64 → 20.81 |
| FP32 sparse attention, synthetic 4096-row mask | Dispatched softmax + SpMM → fused attention | 10.13 → 7.43 | 48.86 → 31.67 |

Splits and INT8 tiles in the table were selected from the measured sweep for each shape. Eight-way Split-K uses 1 MiB of explicit workspace in the highlighted shape. The INT8 fused epilogue matched the integer reference and BF16 epilogue bitwise. At M=512 it reduced the per-call PyTorch allocator peak above resident inputs from 55.0 to 13.5 MiB. The rounded residual sums agreed bit for bit across the RMSNorm suite, and normalized outputs passed the harness tolerances. SpMM, SDDMM and both attention fixtures passed their reference checks.

[Split-K](split-k/) · [INT8 linear](linear-int8/) · [Residual RMSNorm](residual-rms-norm/) · [SpMM](spmm/) · [SDDMM](sddmm/) · [Sparse attention](sparse-attention/)

## Hybrid CSR attention with variable key widths

The BF16 synthetic fixture contains 4,096 rows and 65,536 edges. Both layouts use Tensor Cores for the same 192 windows covering 49,152 edges. Switching from fixed 128-key tiles to adaptive 32-, 64- or 128-key tiles reduced logical plan storage from 234,244 to 172,804 bytes. At the matched four-warp, one-grid launch, Graph latency was 5.89 µs fixed and 6.06 µs adaptive. The adaptive two-warp launch measured 5.63 µs. The maximum absolute error against the reference was 1.15e-5 for both layouts. [Fixed](attention-fixed/) · [Adaptive](attention-adaptive/) · [RTX 3080 experiment](../../rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/variable-key-tiles/)

## Reproduce

From the repository root, use the [benchmark environment](../../../README.md#reproduce-the-benchmark). Install NumPy and SciPy for the attention harness.

```bash
python=.venv/bin/python
"$python" -m pip install 'numpy==2.2.6' 'scipy==1.15.3'
out=results/local/rtx4090-runtime
for phase in 1 2 3; do
  mkdir -p "$out/bias-mlp/run-$phase"
  "$python" linear_bias_mlp_bench.py --seed "$phase" --out "$out/bias-mlp/run-$phase/latency.csv"
  for spec in linear_splitk:split-k linear_int8:linear-int8 residual_rms_norm:residual-rms-norm \
      sparse_spmm:spmm sparse_sddmm:sddmm; do
    "$python" "${spec%:*}_bench.py" --phase "$phase" --out "$out/${spec#*:}/run-$phase"
  done
  "$python" sparse_row_softmax_bench.py --attention --phase "$phase" --out "$out/sparse-attention/run-$phase"
  for layout in fixed adaptive; do
    options=()
    if [[ "$layout" == adaptive ]]; then options+=(--window-adaptive-keys); fi
    "$python" sparse_row_softmax_bench.py --window-launch-sweep --window-key-tile 128 \
      --window-fixture variable-keys --value-dtype bf16 "${options[@]}" \
      --phase "$phase" --out "$out/attention-$layout/run-$phase"
  done
done
for spec in torch:1 fused:1 fused:4; do
  mode=${spec%:*}
  splits=${spec#*:}
  profile="$out/$mode-$splits"
  nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o "$profile" \
    "$python" linear_bias_mlp_bench.py --profile "$mode" --profile-splits "$splits"
  nsys stats --report cuda_gpu_kern_sum --format csv --output "$profile" "$profile.nsys-rep"
done
```
