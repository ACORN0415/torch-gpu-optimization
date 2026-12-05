# Prepared Split-K sensitivity to weight pitch and execution order

[한국어](README.ko.md)

A controlled sweep on RTX 3080 tested extra row pitch, aligned offsets within one weight allocation, and the previous graph. The tests used the same FP16 input values across three processes. No padding change was adopted.

## Weight layout

For each shape and process, all layouts reused one backing allocation, one activation, one output, and one FP32 workspace. Before timing each layout, the harness copied the same weight into the selected view and ran ten warmup replays. Each extra pitch was crossed with offsets of 0, 128, 256, 512, 1,024, 2,048, 4,096 and 8,192 FP16 elements. Both pitch and offset retained at least 256-byte alignment. The table pools the eight offsets, seven batches of 50 replays, and three processes. Extra pitch is measured from the existing 256-byte-aligned row stride.

| M × N × K | +0 elements | +128 | +256 | +512 | +1024 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3 × 255 × 32,771 | 29.49 | 29.47 | 29.59 | 29.53 | 29.57 |
| 1 × 191 × 65,539 | 41.25 | 41.27 | 41.35 | 41.47 | 41.31 |
| 5 × 513 × 24,579 | 41.49 | 41.71 | 41.62 | 41.23 | 41.71 |
| 12 × 1,025 × 12,291 | 42.00 | 42.25 | 42.27 | 42.27 | 44.11 |

On 3 × 255 × 32,771, 59 of 840 timed batches exceeded 35 µs. They occurred at every pitch, with 10–13 batches out of 168 per pitch. For the baseline pitch the eight offset medians were 29.47–29.51 µs. The earlier 37–39 µs process medians remain unexplained. On 5 × 513 × 24,579, +512 elements improved the pooled median by 0.64% at a cost of 513 KiB per weight. On 12 × 1,025 × 12,291, +1,024 elements increased the median by 5.0%.

All 480 shape–layout–process combinations checked the initial result and changed-input replay against a rounded FP64 reference. The reported extra row storage is the size difference a standalone tensor would use. The harness allocates a single slab large enough for every layout.

## Previous graph

Each sample places CUDA events around one prepared Triton replay immediately after a specified predecessor replay on the same stream. Event scheduling gaps can contribute to this wall-on-stream interval, especially without GPU queue saturation. Each number is the median of 21 medians of 30 intervals, in µs. The predecessor execution itself is outside the interval.

| M × N × K | Prepared Triton | Unpacked Triton | PyTorch | Padded CUTLASS |
| --- | ---: | ---: | ---: | ---: |
| 3 × 255 × 32,771 | 31.74 | 32.26 | 32.77 | 33.79 |
| 1 × 191 × 65,539 | 44.03 | 44.03 | 45.06 | 45.06 |
| 5 × 513 × 24,579 | 43.01 | 43.01 | 44.03 | 44.03 |
| 12 × 1,025 × 12,291 | 44.03 | 44.03 | 45.06 | 45.06 |

On the smallest shape, the measured difference between a CUTLASS predecessor and another prepared Triton call was 2.05 µs under this method. That difference leaves most of the earlier 8–10 µs spread unexplained.

## Nsight Systems

The 3 × 255 × 32,771 partial kernel medians were 26.95 µs at the baseline pitch and 26.91 µs with +128 elements and offset 128. On 12 × 1,025 × 12,291, increasing pitch by 1,024 elements moved the partial kernel from 39.60 to 41.04 µs, while the reduction changed from 1.70 to 1.63 µs. Each trace recorded 32 isolated graph replays. [Profiles](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `ba4eb22`. [CUTLASS library build](../../../README.md#reproduce)

```bash
for phase in 1 2 3; do
  OMP_NUM_THREADS=2 python -m torch_gpu_optimization.linear.benchmarks.linear_deep_pitch_stability_bench --phase "$phase" --out "phase-$phase.csv"
  PYTHONPATH=src OMP_NUM_THREADS=2 python \
    results/rtx3080/linear-splitk/cutlass/deep-k/odd-packed/padded-cutlass/pitch-stability/interleave.py \
    --library /tmp/cutlass-linear.so --phase "$phase" --out "interleave-$phase.csv"
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
  --cuda-graph-trace=node --sample=none -o pitch-profile \
  python -m torch_gpu_optimization.linear.benchmarks.linear_deep_pitch_stability_bench --case 0 --profile 0 0
```

[Pitch phases 1](phase-1.csv), [2](phase-2.csv), [3](phase-3.csv) · [Predecessor phases 1](interleave-1.csv), [2](interleave-2.csv), [3](interleave-3.csv)
