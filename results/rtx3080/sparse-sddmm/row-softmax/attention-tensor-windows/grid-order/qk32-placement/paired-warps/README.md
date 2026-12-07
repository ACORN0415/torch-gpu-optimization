# Matched warp counts with short-row QK tile 32 on RTX 3080

[한국어](README.ko.md)

The benchmark captured both warp counts and all four CTA placements on the same pitched BF16 inputs. The window and short-row QK tiles were 32, the long-row QK tile was 16, and the value width was 32. Every variant passed sampled FP64 comparison and matched the identity placement of the same warp count bit for bit before and after CUDA Graph replay with changed input.

Each cell shows the median paired CUDA Graph latency reduction from two to four warps at the same CTA placement. It covers two QK widths, two seeds, and three independent processes. All eight variants were shuffled together in each of 11 timing rounds.

| Mask | Identity | Front | After windows | Interleave |
|---|---:|---:|---:|---:|
| ca-AstroPh | 8.12% | 2.94% | 3.24% | 3.44% |
| email-Eu-core | 16.90% | 9.78% | 13.29% | 7.95% |
| wiki-Vote | 14.38% | 14.08% | 13.75% | 12.25% |
| Synthetic, 17 long rows | 11.48% | 9.19% | 9.78% | 10.61% |
| Synthetic, 68 long rows | 10.47% | 14.43% | 15.00% | 19.43% |

Four warps won 237 of 240 individual comparisons. On ca-AstroPh at QK width 33, Nsight recorded median kernel times of 176.967→160.411 µs for identity and 164.273→155.492 µs for interleave. Threads per CTA rose from 64 to 128 while registers per thread fell from 149 to 80. Grid size and 16 KiB dynamic shared memory were constant. The register footprint per CTA therefore did not shrink. The measured set used explicit online scheduling and one value width, so the default retained two warps.

The shared RTX 3080 lock covered all timing and profiles, with the operator confirming exclusive use. The WSL CUDA process query was empty before each phase. Windows telemetry was not sampled continuously.

[Repeat 1](repeat-1.csv) · [Repeat 2](repeat-2.csv) · [Repeat 3](repeat-3.csv) · [Warp comparisons](warp-effect.csv) · [Nsight launch data](nsys-launch.csv) · [Environment](environment.txt)

Use the shared lock across runs. Run this command in three independent processes with distinct output names.

```bash
export PYTHONPATH="$PWD/src"
fixture_dir=/path/to/spmm-matrices
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_grid_order_bench \
  --qk-tile 32 --short-qk-tile 32 --value-widths 32 --paired-warps --warps 2 4 \
  --pitched --schedules online --modes identity heavy-256 after-windows-256 interleave-256 \
  --matrices "$fixture_dir"/{ca-AstroPh.txt.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --synthetic 2176 --long-rows 17 68 --degrees 96 257 513 --mix-degrees \
  --widths 33 79 --seeds 97 113 --out repeat-1.csv
```
