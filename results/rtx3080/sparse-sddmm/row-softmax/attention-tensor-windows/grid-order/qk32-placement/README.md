# CTA placement with short-row QK tile 32 on RTX 3080

[한국어](README.ko.md)

The mixed grid compares identity against three placements of the CSR bands with padded degree at least 256. The placements move those CTAs to the front, immediately after the Tensor Core windows, or interleave them with the other active CTAs at power-of-two intervals. Empty-row fill keeps its original block indices. The window and short-row QK tiles were configured to 32. Online long rows used tile 16.

Each workload ran in three independent processes with pitched BF16 inputs, FP32 output, QK widths 33 and 79, value width 32, two warps, and two seeds. The table shows median paired CUDA Graph latency reductions relative to identity. Each timing is the median of 11 shuffled rounds. Each candidate won all 12 pairs on each public mask.

| Mask | Pairs | Front | After windows | Interleave |
|---|---:|---:|---:|---:|
| ca-AstroPh | 12 | 10.75% | 10.69% | 9.42% |
| email-Eu-core | 12 | 12.41% | 11.44% | 13.28% |
| wiki-Vote | 12 | 20.19% | 22.10% | 11.99% |
| Synthetic, 17 long rows | 12 | −7.11% | −8.49% | −2.10% |
| Synthetic, 68 long rows | 12 | 7.50% | 7.07% | 8.03% |

All 74 matched conditions recorded the same peak allocation for all four placements. The zero-long-row synthetic and cage12 controls had no eligible heavy CTAs. Reordering remains opt-in because the fastest placement depends on the mask.

GPU checks passed 56 pitched attention and Graph cases, 27 reorder cases, and 16 invalid-input checks. Benchmark cases compared exact FP32 output bits between placements before and after replay on updated input and checked sampled rows against an FP64 reference.

Nsight Systems recorded 128 kernel calls per ca-AstroPh capture at QK width 33. Median kernel times were 176.743 µs for identity, 162.713 µs for front, 162.440 µs for after windows, and 164.283 µs for interleave. All four launched 14,662 CTAs with 64 threads each, 149 registers per thread, and 16 KiB dynamic shared memory.

The complete run held the shared RTX 3080 lock. Windows idle readings and operator confirmation were used for the run because Windows and WSL utilization readings differed. The WSL process query found no compute process before the benchmark phases. Windows telemetry was not sampled continuously during the run.

[Public timings](public-1.csv) · [Synthetic timings](synthetic-1.csv) · [Control](control.csv) · [Nsight launch data](nsys-launch.csv) · [Correctness](correctness.log) · [Environment](environment.txt)

## Reproduce

Use the shared GPU lock for the entire run. Repeat the public and synthetic commands in three independent processes. Use separate output filenames for each repeat.

```bash
export PYTHONPATH="$PWD/src"
fixture_dir=/path/to/spmm-matrices
bench=(python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_grid_order_bench)
common=(--qk-tile 32 --short-qk-tile 32 --value-widths 32 --warps 2 --schedules online --pitched)
modes=(--modes identity heavy-256 after-windows-256 interleave-256)

python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check
"${bench[@]}" "${common[@]}" "${modes[@]}" \
  --matrices "$fixture_dir"/{ca-AstroPh.txt.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --widths 33 79 --seeds 97 113 --out public-1.csv
"${bench[@]}" "${common[@]}" "${modes[@]}" \
  --synthetic 2176 --long-rows 0 17 68 --degrees 96 257 513 --mix-degrees \
  --widths 33 79 --seeds 57 83 --out synthetic-1.csv
"${bench[@]}" "${common[@]}" "${modes[@]}" \
  --matrices "$fixture_dir/cage12.tar.gz" --widths 33 --seeds 57 83 --out control.csv
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o astro-interleave-256 \
  "${bench[@]}" "${common[@]}" --matrices "$fixture_dir/ca-AstroPh.txt.gz" \
  --widths 33 --seeds 97 --profile interleave-256
```
