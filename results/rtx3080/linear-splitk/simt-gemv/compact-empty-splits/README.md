# Compact empty SIMT GEMV splits

[한국어](README.ko.md)

`linear_gemv_split` and `prepare_gemv_split` now accept `compact_splits=True` to omit empty K partitions. Skipping the empty partitions retains the K ranges of the nonempty partitions. The reducer masks unused lanes and can use a smaller power-of-two reduction width. When just one partition is active, the producer writes directly to the output and the global FP32 partial allocation and reduction launch are elided. Both APIs also accept an explicit `reduction_block` size. The prior defaults are unchanged.

```python
from torch_gpu_optimization.linear.linear_gemv_split import prepare_gemv_split

run = prepare_gemv_split(activation, weight, splits=64, block_k=1024,
                         compact_splits=True, reduction_block=256)
output = run()
```

## RTX 3080 measurements

The controls keep the requested split count, weight tile, layout, input, output and loop-stage choice fixed. The tables compare compaction off/on at a reduction block size of 256. Each time in µs is the median across three seeds and 11 batches per seed. A batch executes two CUDA Graph replays containing 32 GEMV calls each and divides the event duration by 64. This amortizes host graph submission across calls and was substantially less variable than the exploratory single-call graph batches. Its absolute times belong to the batched setup. The workspace column counts logical global FP32 partial bytes.

| N × K | Requested → active | FP16 µs | BF16 µs | FP32 partial bytes |
| --- | ---: | ---: | ---: | ---: |
| 32 × 196,608 | 8 → 8 | 21.23 → 21.30 | 21.30 → 21.26 | 1,024 → 1,024 |
| 63 × 8,195 | 64 → 17 | 8.82 → 4.50 | 8.75 → 4.45 | 16,128 → 4,284 |
| 63 × 131,075 | 8 → 8 | 26.02 → 26.00 | 25.97 → 26.00 | 2,016 → 2,016 |
| 67 × 65 | 128 → 1 | 15.66 → 1.57 | 15.66 → 1.55 | 34,304 → 0 |
| 191 × 65,539 | 64 → 33 | 42.40 → 38.06 | 42.51 → 38.19 | 48,896 → 25,212 |
| 257 × 4,099 | 128 → 17 | 28.18 → 7.30 | 28.22 → 7.37 | 131,584 → 17,476 |
| 4,096 × 4,096 | 8 → 8 | 49.87 → 49.89 | 49.92 → 49.92 | 131,072 → 131,072 |

Seven shapes had at least 48% empty splits. Compaction reduced the median by 10.16–90.09% across those 14 dtype–shape combinations, with gains in all 42 process medians. The 67 × 65 and 31 × 251 cases deliberately exercise allocations and launch elision under an overprovisioned split request. When every split was active, the time changes were within 0.57% at the same block size.

## Additional inputs

| N × K | Requested → active | FP16 µs | BF16 µs | FP32 partial bytes |
| --- | ---: | ---: | ---: | ---: |
| 31 × 251 | 64 → 1 | 13.07 → 1.61 | 13.09 → 1.94 | 7,936 → 0 |
| 48 × 163,843 | 8 → 8 | 25.50 → 25.46 | 25.36 → 25.50 | 1,536 → 1,536 |
| 112 × 90,115 | 16 → 15 | 31.39 → 31.41 | 31.31 → 31.44 | 7,168 → 6,720 |
| 129 × 1,027 | 64 → 5 | 9.38 → 3.25 | 9.39 → 3.25 | 33,024 → 2,580 |
| 1,024 × 2,049 | 32 → 5 | 21.07 → 7.44 | 21.14 → 7.49 | 131,072 → 20,480 |

The one-empty-split case at 112 × 90,115 reduced workspace but was slightly slower in both dtypes. The raw files also test 16, 32 and 64 output elements per reduction CTA. Selection of a smaller block size remains optional.

The CUDA caching allocator reported incremental prepared-workspace allocation of 34,304 → 0 bytes at 67 × 65, 131,584 → 17,920 bytes at 257 × 4,099, and 49,152 → 25,600 bytes at 191 × 65,539. This measurement supplies the output buffer and includes allocator rounding.

All 648 timing configurations passed comparison with an FP64 reference rounded to the output dtype, including changed-input graph replay. The tolerances were `atol=0.125`, FP16 `rtol=0.004`, BF16 `rtol=0.008`. Initial maximum absolute error was 0.25 and 0.125 respectively. Separate exact tests cover empty dimensions, signed zero, single or multiple active splits and the five supported reduction widths. The independent review verified the compact allocation formula and timing denominator. [Correctness log](correctness.txt)

## Nsight Systems

Each trace captured 32 replays of a single-call graph. At FP16 67 × 65, compaction reduced the producer from 4,352 CTAs to 34 and removed the reduction node. The compact producer median was 1.73 µs. At 191 × 65,539, producer medians were 41.65 → 37.15 µs and reducer medians were 2.85 → 2.10 µs at block size 256. With compaction and block size 16, the reducer median was 1.63 µs. These node durations are separate from the batched replay measurements. [Profiles](profile/) · [Launch resources](profile/launch-resources.csv)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `e29faeb`.

```bash
for dtype in fp16 bf16; do
  for seed in 1 2 3; do
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench --dtype "$dtype" \
      --seed "$seed" --out "$dtype-seed-$seed.csv"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench --holdout --dtype "$dtype" \
      --seed "$seed" --out "$dtype-holdout-$seed.csv"
  done
done
PYTHONPATH=src python results/rtx3080/linear-splitk/simt-gemv/compact-empty-splits/check_compaction.py
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o compact-profile \
  python -m torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench --case 6 --profile compact-b256
```

FP16 [first sweep sample](fp16-seed-1.csv) · [additional input sample](fp16-holdout-1.csv)

BF16 [first sweep sample](bf16-seed-1.csv) · [additional input sample](bf16-holdout-1.csv)
