# RTX 4090 linear and sparse runtime validation

Measured on 2026-12-05 on one GeForce RTX 4090 (Ada SM89, 24 GiB), Linux, driver 560.28.03, Python 3.10.12, PyTorch 2.14.1+cu126, and Triton 3.8.0. Biased MLP, Split-K, workspace reuse and compact splits ran at `672fc0971c4afbcda587cfe362abe3094e87890b`. The other workloads ran at `0f9513f322268ffae884bf53748f8187cba5f8dc`. Sparse attention also used NumPy 2.2.6 and SciPy 1.15.3. The GPU shared desktop and CUDA workloads. The telemetry records device-wide utilization every two seconds. [Linear and sparse telemetry](telemetry.csv) · [Attention telemetry](supplement-telemetry.csv) · [Split-K follow-up telemetry](split-k-telemetry.csv) · [Command status](status.csv)

Each workload used three fresh processes with the repository's synthetic inputs. Times are pooled medians in µs unless stated otherwise. For biased MLP, each seed contributes its median of nine batches per method. Graph timings use CUDA events. Eager timings use synchronized wall time. Packing and plan preparation are outside steady-state replay. Archived RTX 3080 runs used a separate machine and driver.

## Biased FP16 MLP

This compares two prepacked Triton linears with fused bias, GELU and residual against PyTorch `addmm` with separate GELU and residual operations. The fused path also writes a pitched intermediate. The table compares complete workflows. [Raw timings and errors](bias-mlp/) · [RTX 3080 experiment](../../rtx3080/linear-splitk/tile-raster/row-tile-size/reduction-tile-size/pitched-operands/direct-output/bias-mlp/)

| Rows × input × hidden | Triton splits | PyTorch Graph | Triton Graph |
|---|---:|---:|---:|
| 65 × 513 × 2049 | 1 | 19.65 | 19.13 |
| 65 × 513 × 2049 | 4 | 19.66 | 12.83 |
| 129 × 1025 × 4097 | 1 | 86.88 | 56.33 |
| 129 × 1025 × 4097 | 4 | 86.90 | 41.64 |

Both workflows passed checks against the FP64-based reference before capture and after changing the input. The largest absolute replay error was 0.015625. Nsight Systems 2024.4.2 captured 32 calls at 65 rows and recorded 5 CUDA kernels per PyTorch call, 2 per single-split Triton call, and 4 per four-split call. [Kernel summaries](bias-mlp/profile/)

## Split-K workspace reuse and compact splits

The four-split biased MLP reused one caller-owned FP32 arena across both linear layers. In the 129-row case, both paths measured 41.19 µs in Graph replay. Eager latency was 64.74 µs with allocation and 63.96 µs with reuse. Reuse moved 8,456,208 bytes into resident scratch, and measured per-call incremental PyTorch allocation fell from 8,456,704 bytes to zero. Nsight recorded four kernels per call for both paths. [Raw measurements](workspace-reuse/) · [RTX 3080 experiment](../../rtx3080/linear-splitk/tile-raster/row-tile-size/reduction-tile-size/pitched-operands/direct-output/bias-mlp/workspace-reuse/)

For FP16 M=65, N=2049, K=65, compact scheduling executed 3 of the 64 requested splits. Graph latency fell from 30.82 to 4.92 µs and logical scratch from 34,095,360 to 1,598,220 bytes. With all 64 splits active at M=129, N=1025, K=2048, the medians were 36.60 and 36.68 µs. Both paths matched exactly after input mutation in all four shapes. Nsight recorded 99 output tiles in the 65-row case and confirmed that the partial kernel launched 3 split partitions per tile with compaction and 64 with the full grid. [Launch grids](compact-splits/profile/launch-grid.csv) [Raw measurements](compact-splits/) · [RTX 3080 experiment](../../rtx3080/linear-splitk/compact-empty-splits/)

## Dense and sparse operators

| Workload | Baseline → project path | Graph µs | Eager µs |
|---|---|---:|---:|
| FP16 linear, M=16, N=2048, K=4096 | PyTorch linear → Triton 8-way Split-K | 14.66 → 8.13 | 15.57 → 30.71 |
| BF16 linear, same shape | PyTorch linear → Triton 8-way Split-K | 18.95 → 8.19 | 20.14 → 30.65 |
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
  mkdir -p "$out"/{bias-mlp,workspace-reuse,compact-splits}/run-"$phase"
  "$python" linear_bias_mlp_bench.py --seed "$phase" --out "$out/bias-mlp/run-$phase/latency.csv"
  "$python" linear_bias_mlp_bench.py --workspace-sweep --seed "$phase" --out "$out/workspace-reuse/run-$phase/latency.csv"
  "$python" linear_compact_splits_bench.py --seed "$phase" --out "$out/compact-splits/run-$phase/latency.csv"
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
for spec in torch:1 fused:1 fused:4 reuse:4 full:64 compact:64; do
  mode=${spec%:*}
  splits=${spec#*:}
  profile="$out/$mode-$splits"
  if [[ "$splits" == 64 ]]; then
    args=(linear_compact_splits_bench.py --profile "$mode")
  else
    args=(linear_bias_mlp_bench.py --profile "$mode" --profile-splits "$splits")
  fi
  nsys profile --trace=cuda --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o "$profile" \
    "$python" "${args[@]}"
  nsys stats --report cuda_gpu_kern_sum --format csv --output "$profile" "$profile.nsys-rep"
done
```
