# Matched short-row QK tiles and CTA placement on RTX 3080

[한국어](README.ko.md)

The benchmark captured all eight combinations of tiles 16 and 32 and four CTA placements on the same pitched BF16 inputs and timed them in the same 11 shuffled rounds. The window QK tile stayed at 32, the online long-row tile stayed at 16, and each CTA used two warps. Each combination passed the sampled FP64 reference and matched the identity placement bit for bit at its own tile size before and after CUDA Graph replay with changed inputs.

Each column reports the median paired Graph latency reduction from tile 16 to 32 while holding placement fixed. Each cell covers two QK widths, two seeds, and three independent processes.

| Mask | Identity | Front | After windows | Interleave |
|---|---:|---:|---:|---:|
| ca-AstroPh | 3.22% | 3.03% | 4.86% | 2.94% |
| email-Eu-core | 0.47% | 2.41% | 2.13% | 3.22% |
| wiki-Vote | 1.13% | 1.46% | 0.81% | 0.85% |
| Synthetic, 17 long rows | −0.48% | −0.38% | −0.41% | 0.22% |
| Synthetic, 68 long rows | 6.53% | −0.35% | −0.18% | 0.16% |

Tile 32 improved the median under every placement on the three public masks. On the synthetic mask with 68 long rows, the identity improvement mostly disappeared when the heavy CTAs moved. The results support keeping tile size and placement as independent options.

For ca-AstroPh at QK width 33, Nsight median kernel time changed from 180.314 to 177.000 µs with identity placement and from 166.276 to 164.047 µs with interleave. Registers per thread rose from 128 to 149 in both placements, with the same grid and shared memory. Each capture sampled 128 calls.

The run used the shared RTX 3080 lock and checked for other CUDA processes visible to WSL before each process and profile. The operator had confirmed exclusive GPU use. Windows telemetry was not continuously recorded.

[Repeat 1](repeat-1.csv) · [Repeat 2](repeat-2.csv) · [Repeat 3](repeat-3.csv) · [Tile effects](tile-effect.csv) · [Nsight launch data](nsys-launch.csv)

Run the benchmark in three independent processes, changing the output filename each time. Hold the shared GPU lock across all runs and profiling.

```bash
export PYTHONPATH="$PWD/src"
fixture_dir=/path/to/spmm-matrices
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_grid_order_bench \
  --qk-tile 32 --paired-short-qk-tiles 16 32 --value-widths 32 --warps 2 --pitched \
  --modes identity heavy-256 after-windows-256 interleave-256 \
  --matrices "$fixture_dir"/{ca-AstroPh.txt.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --synthetic 2176 --long-rows 17 68 --degrees 96 257 513 --mix-degrees \
  --widths 33 79 --seeds 97 113 --schedules online --out repeat-1.csv
```
