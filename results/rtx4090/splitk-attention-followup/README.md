# RTX 4090 Split-K, CUTLASS and hybrid attention follow-up

[한국어](README.ko.md) · [Reproduction commands](reproduce.md)

Measured on 2026-12-05 on one GeForce RTX 4090 (SM89, 128 SMs) at source revision `b777e2bab53a58d45298a8b251d5faccaeef7594`. The host used driver 560.28.03, Python 3.10.12, PyTorch 2.14.1+cu126 and Triton 3.8.0. CUTLASS v3.8.0 uses SM80 tensor-op kernels compiled for SM89 with CUDA 12.6.20. The GPU shared desktop and CUDA workloads. Timings are pooled medians in microseconds across three seeded processes. Graph uses CUDA events. Eager uses synchronized wall time. [CUTLASS version](https://github.com/NVIDIA/cutlass/releases/tag/v3.8.0) · [Initial telemetry](telemetry.csv) · [Follow-up telemetry](supplement-telemetry.csv) · [Exit codes](status.csv)

## Deterministic Split-K partitions

Each listed path uses the same synthetic FP16 inputs and writes into a caller-provided output. Compact omits empty partitions, balanced spreads K tiles across the requested splits, and single can write a lone active partition directly. Narrow uses the next power of two of the active partition count for reduction.

| Case, M × N × K | Paths | Graph (µs) |
| --- | --- | ---: |
| 129 × 1025 × 2049 | Compact → balanced | 25.22 → 38.44 |
| 65 × 2049 × 17 | Compact → single | 3.77 → 2.25 |
| 65 × 2049 × 65 | Compact → narrow | 4.92 → 4.98 |

Balanced used 64 active partitions on the K=2049 case while compact used 33. The largest absolute deviation from full Split-K was 0.0625 in the balanced sweep. The single active fast path at K=17 eliminated 532,740 bytes of logical FP32 scratch. Its profile shows one kernel per call versus two for compact. Narrow matched the full output exactly across the measured inputs and changed pooled Graph latency by at most 0.12 µs relative to compact. [Balanced runs](balanced/) · [Single-active runs](single/) · [Narrow runs](narrow/) · [Kernel profiles](profile/)

## CUTLASS versus Triton

The harness reuses the output and compares supported methods against an FP64 reference before and after an input change. CUTLASS uses the same schedules and two tile sizes as the archived RTX 3080 comparison. The tested CUTLASS configurations rejected the odd-stride case with their alignment check. The best method in each column is selected from the in-sweep results. Seven interleaved Graph batches of 50 calls per seed contribute to each median. [RTX 3080 methodology](../../rtx3080/linear-splitk/cutlass/README.md)

| M × N × K | PyTorch (µs) | Best Triton (µs) | Best CUTLASS (µs) |
| --- | ---: | --- | --- |
| 1 × 512 × 4096 | 7.58 | 4.69 (streamk) | 7.48 (streamk-64) |
| 16 × 2048 × 4096 | 14.95 | 8.53 (splitk) | 10.89 (splitk-64) |
| 65 × 2048 × 1024 | 8.01 | 7.24 (unsplit) | 7.41 (streamk-64) |
| 129 × 4096 × 2048 | 32.36 | 31.52 (unsplit) | 24.68 (streamk-64) |
| 512 × 4096 × 4096 | 212.68 | 130.99 (unsplit) | 109.47 (basic-128) |
| 65 × 2049 × 1025 | 10.85 | 12.12 (splitk) | — |

The Stream-K and tail studies below use separate sweeps. The fastest Stream-K or tail entry and fastest CUTLASS entry are selected independently at each tested shape. [Base sweep](cutlass/) · [Stream-K tiles](stream-tiles/) · [Tail tiles](tail-tiles/)

| M × N × K | Triton unsplit (µs) | Tuned Triton method (µs) | Best CUTLASS (µs) |
| --- | ---: | --- | --- |
| 16 × 2048 × 4096 | 22.28 | 9.58 (streamk-16x3) | 10.91 (splitk-64) |
| 129 × 4096 × 2048 | 31.57 | 27.01 (streamk-64x3) | 24.74 (streamk-64) |
| 512 × 4096 × 4096 | 124.11 | 124.87 (streamk-64x3) | 106.58 (streamk-128) |
| 130 × 4096 × 2048 | 29.02 | 25.01 (streamk-64x3) | 23.04 (streamk-64) |
| 513 × 4096 × 4096 | 195.58 | 130.01 (streamk-64x3) | 133.55 (streamk-128) |
| 65 × 2049 × 1025 | 14.58 | 12.98 (streamk-16x3) | — |
| 129 × 4096 × 2048 | 31.51 | 26.56 (tail-64x2-row-major) | 24.51 (streamk-64) |
| 512 × 4096 × 4096 | 127.86 | 126.15 (tail-64x4-wave2) | 106.27 (streamk-128) |
| 513 × 4096 × 4096 | 188.58 | 141.72 (tail-64x2-row-major) | 137.56 (streamk-128) |
| 64 × 4384 × 4096 | 32.34 | 27.10 (tail-64x4-wave2) | 21.61 (streamk-64) |
| 65 × 2049 × 1025 | 15.76 | 13.54 (tail-32x2) | — |
| 257 × 4032 × 3072 | 65.21 | 57.40 (tail-64x2) | 62.87 (basic-64) |

## Hybrid CSR attention

The direct BF16 output path was faster in Graph and eager timing on every tested mask. Each pair uses the same BF16 Q/K/V, plan and launch schedule. The mixed fixture uses a one-grid launch, and the clustered fixture uses separate hybrid paths. The measured incremental PyTorch allocation on the mixed mask fell from 1,646,592 to 548,864 bytes. It includes the BF16 output. The direct BF16 profile on the mixed mask recorded one kernel per replay versus two for the cast path. [Mixed](bf16-mixed/) · [Clustered](bf16-clustered/) · [bcsstk17](bf16-bcsstk17/)

| Mask | Graph, cast → direct (µs) | Eager, cast → direct (µs) |
| --- | ---: | ---: |
| Mixed, V=67 | 9.62 → 7.90 | 35.82 → 32.02 |
| Clustered, V=64 | 4.38 → 3.06 | 24.88 → 20.72 |
| bcsstk17, V=64 | 21.85 → 19.78 | 44.70 → 39.89 |

The QK sweep uses a two-warp grid, BF16 Q/K/V and FP32 output. It varies the Tensor Core QK feature tile while holding each plan and the SIMT algorithm fixed. The 32-wide QK tile had the lowest Graph median on both the width-93 variable-key fixture and bcsstk17. The largest error relative to the FP64-based reference was 1.55e-5. The bcsstk17 runs reuse the real matrix sparsity pattern with generated Q, K and V. [Mixed](qk-mixed/) · [Variable keys](qk-variable/) · [bcsstk17](qk-bcsstk17/) · [Matrix source](https://sparse.tamu.edu/HB/bcsstk17)

| Mask and widths | QK tile 16, Graph / eager (µs) | QK tile 32 | QK tile 64 |
| --- | ---: | ---: | ---: |
| Mixed, QK=64 / V=67 | 8.02 / 31.14 | 8.18 / 31.53 | 8.02 / 31.50 |
| Variable keys, QK=93 / V=64 | 9.19 / 31.46 | 9.13 / 31.55 | 9.39 / 31.59 |
| bcsstk17, QK=64 / V=64 | 21.14 / 40.02 | 19.88 / 39.67 | 20.31 / 39.54 |

[Correctness checks](correctness.log) · [Nsight Systems 2024.4.2 summaries](profile/)
