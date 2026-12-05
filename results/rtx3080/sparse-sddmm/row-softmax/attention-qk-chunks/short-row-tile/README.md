# Independent QK tile width for short online CSR rows

[한국어](README.ko.md)

An online CSR attention launch can process short rows in a packed or whole-row SIMT path. `short_qk_tile` selects the feature tile for those rows. The hybrid path applies it to residual bands with padded degree at most 32 when online rows are present. Long online rows continue to use 16-feature chunks. Tensor Core windows retain their own feature tile, and the short-row override is inactive when online execution is inactive. The option can change the reduction association in short rows.

The RTX 3080 main run used four masks, QK widths 33 and 79, BF16 Q/K/V and FP32 output, two seeds, and split and mixed execution. Synthetic input had 2,048 rows and 513-degree long rows. Matched Graph timings were interleaved in nine rounds. Every route and changed-input replay passed a sampled FP64 reference check. Replay outputs on windows, empty rows and long SIMT rows were bitwise identical across tile choices.

| Short-row tile | Main pairs | Faster pairs | Median latency change |
|---|---:|---:|---:|
| 32 | 32 | 19 | −0.4% |
| 64 | 32 | 12 | +2.2% |

At ca-AstroPh, 32 improved seven of eight main pairs with a 3.0% median reduction. In three fresh processes targeting that mask at QK widths 33 and 79 in the mixed path, all six pairs improved and their two-pair process medians ranged from 3.2% to 4.2%. email-Eu-core generally saw smaller reductions. The 16-feature configuration is used by default.

For QK width 79, V width 32 and seed 83, Nsight Systems measured one mixed kernel per call. Its median in µs for 16, 32 and 64 was 251.99, 241.88 and 267.94 on ca-AstroPh, and 34.72, 34.39 and 35.17 on email-Eu-core. All results were collected on one shared RTX 3080.

```sh
export PYTHONPATH="$PWD/src"
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_short_qk_bench \
  --sizes 2048 --matrices results/local/spmm-matrices/{email-Eu-core.txt.gz,wiki-Vote.txt.gz,ca-AstroPh.txt.gz} \
  --widths 33 79 --seeds 57 83 --out /tmp/short-qk.csv
```

[Paired data](paired.csv) · [Repeat 1](rep-1.csv) · [Repeat 2](rep-2.csv) · [Repeat 3](rep-3.csv) · [ca-AstroPh 32 profile](ca-AstroPh.txt.gz-short-32-kernel.csv)

Grid size, threads per block and dynamic shared memory were equal between the three tile options within each capture. Compiled registers per thread were 128, 149 and 250 for tiles 16, 32 and 64. [Launch metadata](nsys-launch.csv)

The final module passed the attention regression harness and verified eight more paired cases using the 1,024-row synthetic fixture and ca-AstroPh at seed 101. [Entrypoint check](entrypoint-check.csv) · [Regression log](final-check.log) · [Environment](environment.txt)
