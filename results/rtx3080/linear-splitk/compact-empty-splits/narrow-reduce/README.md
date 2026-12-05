# Narrower Split-K reduction on RTX 3080

[한국어](README.ko.md)

With compact Split-K storage, `narrow_reduce=True` uses a reduction width equal to the next power of two of the number of nonempty partitions. It keeps the same workspace allocation as compact Split-K. The option can change FP32 summation order.

| M × N × K | Compact (µs) | Narrow (µs) |
| --- | ---: | ---: |
| 65 × 2049 × 65 | 11.67 | 11.59 |
| 129 × 1025 × 257 | 17.08 | 17.10 |
| 129 × 1025 × 993 | 60.19 | 60.05 |
| 129 × 1025 × 1025 | 62.20 | 61.89 |
| 129 × 1025 × 2048 | 112.21 | 112.23 |
| 129 × 1025 × 2049 | 76.35 | 76.06 |

The table pools nine CUDA Graph rounds from each of three seeds. Output error relative to full Split-K was zero for these inputs. Nsight Systems measured a 2.432 µs median for both reduction kernels in the profiled case. The largest median latency reduction was below 1%, so the option remains opt-in.

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv) · [Correctness](correctness.txt) · [Compact trace](compact-nsys.csv) · [Narrow trace](narrow-nsys.csv)
