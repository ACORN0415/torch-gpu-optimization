# Workspace-free SIMT GEMV and explicit K-loop pipelining

[한국어](README.ko.md)

For single-row linear, `prepare_gemv_split(..., splits=1)` launches one SIMT kernel and writes the output directly. It uses no dedicated global FP32 partial buffer. The explicit `loop_stages` option applies Triton's loop pipelining to K loads. The omitted default keeps the prior schedule. Fixed weights can be aligned once and supplied to every prepared path.

```python
from torch_gpu_optimization.linear.linear_gemv_split import pack_gemv_weight, prepare_gemv_split

packed_weight = pack_gemv_weight(weight)
run = prepare_gemv_split(activation, packed_weight, splits=1, rows_per_cta=4,
                         block_k=1024, num_warps=4, fast_bulk=True, loop_stages=4)
output = run()
```

This example is the setting measured for N=96, K=98,307. The shape, dtype and tensor storage stay fixed, and the activation may be updated in place between calls.

## RTX 3080 results

Each cell is FP16 / BF16 in µs and pools 33 batches of 50 graph replays across three seeded processes. Tested controls include original-stride PyTorch, prepared Tensor Core Split-K using the shape-based split setting and tuned reduction block, and prepared 16-way SIMT Split-K. All custom methods read the same aligned weights and reuse the same FP16/BF16 output buffer. Timing excludes weight packing, graph capture and allocations. Sample selection is retrospective within each column.

| N × K | Fastest control | Direct GEMV | Direct with pipelining |
| --- | ---: | ---: | ---: |
| 32 × 196,608 | 23.18 / 23.29 | 38.56 / 39.24 | 31.44 / 31.01 |
| 63 × 131,075 | 28.39 / 28.10 | 32.26 / 32.24 | 28.90 / 28.67 |
| 191 × 65,539 | 39.18 / 39.20 | 37.78 / 37.81 | 38.15 / 38.30 |
| 256 × 16,384 | 17.22 / 16.83 | 15.24 / 15.13 | 15.46 / 15.34 |
| 513 × 8,209 | 16.98 / 17.02 | 15.73 / 15.59 | 15.93 / 16.10 |
| 1,024 × 4,096 | 16.81 / 16.34 | 15.26 / 15.01 | 15.75 / 15.59 |
| 2,048 × 4,096 | 28.36 / 28.59 | 26.29 / 26.28 | 26.81 / 26.64 |
| 4,096 × 4,096 | 50.79 / 50.75 | 48.70 / 48.64 | 49.03 / 48.93 |

For the six original shapes with N ≥ 191, unpipelined direct GEMV had the lowest pooled median in both dtypes. At N=32 and N=63 the four-stage loop improved the best direct median by 10.4–21.0%, with the split controls still ahead. For N=4,096 and K=4,096 the Tensor Core configuration also uses one launch and zero global partial workspace.

## Additional inputs

| N × K | Fastest control | Direct GEMV | Direct with pipelining |
| --- | ---: | ---: | ---: |
| 48 × 163,843 | 27.34 / 27.26 | 36.39 / 37.01 | 32.60 / 31.87 |
| 96 × 98,307 | 30.90 / 30.92 | 31.38 / 31.19 | 30.23 / 30.51 |
| 257 × 12,291 | 14.09 / 14.54 | 13.15 / 13.29 | 13.33 / 13.68 |
| 640 × 8,195 | 21.15 / 21.85 | 18.55 / 18.78 | 19.31 / 19.21 |
| 3,072 × 4,096 | 39.73 / 39.63 | 37.23 / 37.34 | 37.50 / 37.48 |

For N=96, K=98,307, a fixed four-row, BK=1,024, four-warp, four-stage configuration took 30.23 / 30.58 µs versus 30.90 / 30.92 µs for SIMT Split-K. It won all six dtype–process comparisons against that control and avoided its 6,144-byte partial buffer. N and K vary across the other shapes, so an N-only crossover is unsupported.

Across the first sweep, pipeline sweep and additional inputs, 2,214 combinations passed comparison to an FP64 reference rounded to the output dtype at initialization and after changing the CUDA Graph input. The tolerance was `atol=0.125`, FP16 `rtol=0.004`, BF16 `rtol=0.008`. Exact integer tests also covered both APIs with masked odd K, inactive split tails, loop pipelining and changed-input replay. [Correctness log](correctness.txt)

## Nsight Systems

At FP16 N=96, K=98,307, the four-row tile launched 24 CTAs in both directly matched runs. The producer node median was 73.64 µs without the loop annotation and 30.11 µs with four stages. Dynamic shared memory rose from 64 bytes to 30 KiB per CTA. The split control launched producer and reduction nodes with medians of 29.06 and 1.73 µs. At FP16 N=256, K=16,384, direct GEMV ran one node at 14.21 µs. Tensor Core Split-K ran nodes at 14.22 and 1.73 µs. Each trace captured 32 isolated replays. [Profiles](profile/) · [Launch resources](profile/launch-resources.csv)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `12e0366`.

```bash
for dtype in fp16 bf16; do
  for seed in 1 2 3; do
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_prepared_crossover_bench --dtype "$dtype" \
      --seed "$seed" --out "$dtype-seed-$seed.csv"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_prepared_crossover_bench --pipeline-sweep --dtype "$dtype" \
      --seed "$seed" --out "$dtype-pipeline-$seed.csv"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_prepared_crossover_bench --pipeline-sweep --holdout --dtype "$dtype" \
      --seed "$seed" --out "$dtype-holdout-$seed.csv"
  done
done
PYTHONPATH=src python results/rtx3080/linear-splitk/simt-gemv/prepared-crossover/check_prepared.py
```

FP16 [pipeline sweep sample](fp16-pipeline-1.csv), [additional input sample](fp16-holdout-1.csv)

BF16 [pipeline sweep sample](bf16-pipeline-1.csv), [additional input sample](bf16-holdout-1.csv)
