# Stream-K tile height and producer pipeline on RTX 3080

[한국어](README.ko.md)

The Triton Stream-K API now accepts 16-, 32-, and 64-row tiles, optional pipeline depth, and a K loop that separates the masked final tile from complete tiles. The original 16-row configuration is the default. Output tile width is 64 and K tile depth is 32 throughout the study. The program grid and reducer use the selected tile height. The compact workspace can grow with both tile height and program count.

The benchmark tests the original path and four preselected configurations. The names give the row tile height and the requested program count as a multiple of 68 SMs. The 32×2 variant uses four pipeline stages and the other variants use three. All four use `full_k=True`. M=130 is a neighboring holdout. M=513 also appeared in preliminary screening. The odd N and K row exercises the masked tail and excludes CUTLASS configurations that require aligned strides.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, CUTLASS v3.8.0, source `2947d12`. Each of three seeds supplied seven interleaved CUDA Graph timing batches of 50 replays. Every supported configuration passed comparison with FP64 rounded to FP16, and changed-input replay also passed. The focused FP16/BF16 checks cover wide output tiles, a partial final K tile, direct output, workspace reduction, and rejection of oversized reducer tiles before launch.

## Results

Pooled CUDA Graph medians in µs. Each row gives the quickest tuned Stream-K variant and the quicker of the two native CUTLASS Stream-K tiles.

| M × N × K | Original Stream-K | Tuned Stream-K | Triton unsplit | CUTLASS Stream-K |
| --- | ---: | ---: | ---: | ---: |
| 16 × 2048 × 4096 | 40.63 | 35.98 (16×3) | 52.39 | 38.81 |
| 129 × 4096 × 2048 | 406.67 | 132.10 (64×3) | 85.89 | 85.69 |
| 512 × 4096 × 4096 | 2039.73 | 570.18 (64×2) | 573.54 | 510.36 |
| 130 × 4096 × 2048 | 424.96 | 103.81 (64×3) | 97.14 | 103.46 |
| 513 × 4096 × 4096 | 3474.53 | 713.87 (64×3) | 625.58 | 602.99 |
| 65 × 2049 × 1025 | 55.79 | 39.34 (32×2) | 33.36 | — |

The tuned variants cut median latency by 68% at M=129 and 72% at M=512 relative to the original Stream-K. The quickest CUTLASS Stream-K still led at both sizes. At M=129, the tuned variant reserves 6.375 MiB, up from 544 KiB. At M=512 it reserves 4.25 MiB. The unsplit Triton kernel requires no explicit partial workspace and remains a competitive choice.

Over 32 eager calls at M=129, Nsight Systems measured producer and reducer kernel medians of 245.58 and 2.27 µs for the original, 89.04 and 3.06 µs for 16×3, and 63.97 and 8.35 µs for 64×3. Triton unsplit and CUTLASS 64×64 Stream-K measured 58.33 and 57.48 µs in a single kernel each. Those timings come from separate captures and are distinct from the Graph replay results above.

[Original Stream-K](triton-streamk.csv) · [16×3](triton-streamk-16x3.csv) · [64×3](triton-streamk-64x3.csv) · [Unsplit](triton-unsplit.csv) · [CUTLASS](cutlass-streamk-64.csv)

## Reproduce

Build the native library using the [CUTLASS comparison commands](../README.md#reproduce).

```sh
python -c 'from torch_gpu_optimization.linear.benchmarks.linear_splitk_bench import check_stream_edges; check_stream_edges()'
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench --stream-tiles --library /tmp/cutlass-linear.so \
    --seed "$seed" --out "/tmp/stream-tiles-$seed.csv"
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --sample=none -o /tmp/stream-tiles-profile python -m torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench \
  --stream-tiles --library /tmp/cutlass-linear.so --case 1 --profile triton-streamk-64x3
nsys stats --report cuda_gpu_kern_sum --format csv /tmp/stream-tiles-profile.nsys-rep
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv) · [Correctness checks](correctness.txt)
