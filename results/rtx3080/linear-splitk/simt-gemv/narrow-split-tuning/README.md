# Eight-way SIMT GEMV for narrow outputs and long K

[한국어](README.ko.md)

This study compares 2, 4, 8 and 16 K splits for single-row linear on an RTX 3080. It covers three row/K tile shapes and omitted or four-stage K-loop pipelining. The prepared SIMT methods reuse the same aligned weights and output. PyTorch uses the original weight layout. The initial comparison includes prepared Tensor Core Split-K and direct, single-launch SIMT controls.

The selected eight-split configuration uses two weight rows per CTA, K tile 512 and four loop stages for N ≤ 48, and one row, K tile 1,024 and the omitted loop-stage option for larger N in the tested set. Both choices use four warps, full K blocks and a masked tail. The historical 16-split comparator uses two rows and K tile 512, with the loop-stage option omitted. A duplicate 16-split invocation and 16-split versions with each selected setting are included to estimate measurement variation and isolate the split-count effect.

```python
from torch_gpu_optimization.linear.linear_gemv_split import pack_gemv_weight, prepare_gemv_split

packed_weight = pack_gemv_weight(weight)
run = prepare_gemv_split(activation, packed_weight, splits=8, rows_per_cta=2,
                         block_k=512, num_warps=4, fast_bulk=True, loop_stages=4)
output = run()
```

## Results

Each timing cell is FP16 / BF16 in µs. A pooled median combines 33 batches of 50 graph replays across three seeded processes. Graph capture, setup, weight packing and synchronization outside the timed event range are separate from these timings. The scratch column is the logical FP32 partial buffer payload. It excludes allocator rounding, output, on-chip storage and the retained packed weight.

| N × K | FP16 16 splits → selected 8 | BF16 16 splits → selected 8 | Partial buffer, bytes |
| --- | ---: | ---: | ---: |
| 32 × 196,608 | 23.16 → 22.94 | 23.08 → 22.77 | 2,048 → 1,024 |
| 48 × 163,843 | 27.30 → 26.93 | 27.53 → 26.87 | 3,072 → 1,536 |
| 63 × 131,075 | 28.30 → 27.91 | 28.34 → 27.87 | 4,032 → 2,016 |
| 96 × 98,307 | 30.78 → 30.41 | 31.03 → 30.74 | 6,144 → 3,072 |
| 191 × 65,539 | 39.10 → 38.81 | 39.61 → 38.77 | 12,224 → 6,112 |

The selected eight-split configuration beat the historical baseline in all ten pooled cases by 0.73–2.38%, and in all 30 process medians. When row tile, K tile, loop depth and warp count were held fixed, eight versus 16 splits improved the ten pooled medians by 0.44–1.96%. The published maximum initial absolute discrepancy was 0.5 in both dtypes.

## Additional inputs

The same two choices were fixed before measuring these inputs. Each control below is the historical 16-split SIMT configuration.

| N × K | FP16 16 splits → selected 8 | BF16 16 splits → selected 8 | Partial buffer, bytes |
| --- | ---: | ---: | ---: |
| 40 × 172,035 | 25.35 → 24.43 | 25.05 → 24.45 | 2,560 → 1,280 |
| 56 × 147,459 | 28.55 → 28.10 | 28.28 → 27.59 | 3,584 → 1,792 |
| 72 × 114,691 | 29.39 → 28.41 | 28.20 → 27.71 | 4,608 → 2,304 |
| 112 × 90,115 | 39.83 → 36.88 | 34.26 → 32.42 | 7,168 → 3,584 |

In the full sweep, the selected eight-split setting beat the historical 16-split baseline in all eight pooled comparisons, but won only five of eight when tiling and loop depth were matched. Identical 16-split settings varied sharply at FP16 N=112 (39.83 and 35.47 µs). A focused repeat using four controls gave 34.67 and 34.84 µs for those two equivalent settings, 33.20 µs for the matched 16-split variant and 32.79 µs for the selected eight-split variant. In BF16 the focused matched comparison was 33.16 → 32.85 µs. The wide sweep's direct GEMV control was also competitive at N=112 and needs no partial buffer.

All 1,698 measured combinations passed the output-dtype-rounded FP64 reference tests, including a graph replay after changing the activation. Tolerances are `atol=0.125`, FP16 `rtol=0.004` and BF16 `rtol=0.008`. Independent review checked the implementation, timing and workspace calculation.

## Nsight Systems

FP16 32 × 196,608 used 128 producer CTAs and 9 KiB of shared memory per block in the selected eight-split four-stage setting. The matched 16-split setting used 256 producer CTAs at the same shared memory size, with producer/reduction medians of 20.11/1.63 µs versus 20.23/1.47 µs for eight splits. The historical unannotated baseline used 2 KiB of shared memory and took 20.45/1.60 µs. At FP16 63 × 131,075 the matched eight-split and 16-split producer medians were 25.57 and 26.18 µs. Each profile contains 32 isolated graph replays. [Profiles](profile/) · [Launch resources](profile/launch-resources.csv)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `287ae59`.

```bash
for dtype in fp16 bf16; do
  for seed in 1 2 3; do
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_prepared_crossover_bench --split-sweep --dtype "$dtype" \
      --seed "$seed" --out "$dtype-seed-$seed.csv"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_prepared_crossover_bench --split-sweep --holdout --dtype "$dtype" \
      --seed "$seed" --out "$dtype-holdout-$seed.csv"
  done
done
for dtype in fp16 bf16; do
  for seed in 1 2 3; do
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_prepared_crossover_bench --split-sweep --holdout \
      --split-control-check --case 3 --dtype "$dtype" --seed "$seed" --out "$dtype-control-$seed.csv"
  done
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o split-profile \
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_prepared_crossover_bench --split-sweep --case 0 --profile simt-r2-bk512-s8-stage4
```

FP16 [first sweep sample](fp16-seed-1.csv), [additional input sample](fp16-holdout-1.csv)

BF16 [first sweep sample](bf16-seed-1.csv), [additional input sample](bf16-holdout-1.csv)
