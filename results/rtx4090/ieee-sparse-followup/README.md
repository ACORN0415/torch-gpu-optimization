# RTX 4090 IEEE linear, hybrid SDDMM and SpMM

[한국어](README.ko.md) · [Reproduction commands](reproduce.md)

Measured on 2026-12-05 at source revision `ad1323d3e98b5b177d5e721bb50e9559a2d77ba8` on one GeForce RTX 4090 (SM89). The runtime was driver 560.28.03, Python 3.10.12, PyTorch 2.14.1+cu126, Triton 3.8.0, NumPy 2.2.6 and SciPy 1.15.3. The GPU was shared with desktop and CUDA processes. Graph measures device time via CUDA events. Eager measures synchronized wall time. [IEEE telemetry](ieee-telemetry.csv) · [Sparse telemetry](sparse-telemetry.csv) · [Rerun telemetry](rerun-telemetry.csv) · [Run status](status.csv)

## Packed IEEE linear

The shipped selector uses the tiled packed kernel on SM89. The forced comparison uses the same packed weights, split length and reduction for both producers. The benchmark checks that the packed and row-major IEEE paths match bit for bit before capture and after input mutation. The seeded checks also exercise pitches, flattened grids, signed zero and empty shapes.

| BF16, M=1, N=4096, K=4096 | Primary Graph (µs) | Repeat Graph (µs) |
| --- | ---: | ---: |
| Row-major IEEE | 140.06 | 140.00 |
| Packed IEEE | 33.06 | 33.09 |
| PyTorch cached FP32 weights | 71.62 | 71.57 |
| PyTorch cast per call | 119.55 | 119.46 |

The table takes the median of three seed medians per session. Graph timing excludes packing. The primary median pack time was 237.17 µs, the packed workspace used 128 KiB of resident split scratch, and retaining the original weights adds a 32 MiB low-precision copy. PyTorch uses its own FP32 reduction order. On the same BF16 shape, the forced single-row kernel took 14.84 µs versus 32.38 µs for the forced tiled producer with the same reducer. The single-row producer won 12 of 162 matched shape, precision and seed cases across the sweep. [Primary](ieee-packed.csv) · [Repeat](ieee-repeat.csv) · [Forced schedules](ieee-schedules.csv) · [Nsight summaries](profile/) · [RTX 3080 results](../../rtx3080/linear-ieee/packed-weights/)

## Matched CUTLASS SIMT

After `main` advanced to `ec9d6d9`, the matched comparison ran from merge revision `e3f8986`. CUTLASS v3.8.0 was compiled for SM89 with CUDA 12.6.20. Both FP32 producers used the same packed low-precision weights, explicit split intervals, scratch layout and Triton reducer. All 104 conditions passed the sampled FP64 checks and matched bit for bit in outputs, changed-input replay and exposed partials. [Base](cutlass-ieee/train.csv) · [Held-out](cutlass-ieee/heldout.csv) · [Repeat](cutlass-ieee/repeat.csv) · [Edge cases](cutlass-ieee/edge.csv) · [GPU telemetry](cutlass-ieee/telemetry.csv)

The shipped SM89 Triton path led CUTLASS in 24 of 48 base cases and in none of the 42 held-out or 12 repeat cases. At BF16 M=32, N=K=4096, its base median was 63.42 µs versus 41.37 µs for CUTLASS. Forcing Triton's 128-column, K32, four-warp tile gave 37.63 µs in that shape and 37.59 µs in the repeated session. At the held-out BF16 M=12, N=6145, K=3073 shape, CUTLASS led the fastest forced Triton tile, 31.30 versus 35.19 µs. [RTX 3080 comparison](../../rtx3080/linear-ieee/cutlass-simt/)

## Hybrid SDDMM

On bcsstk17 at width 128, the per-segment encoding shrank destination metadata from 241,496 to 91,182 bytes versus int32 and from 128,296 bytes versus group-u16. Both input dtypes passed the FP64 reference, exact cross-layout comparisons and changed-input Graph replay. These are medians across three seed medians for the one-grid launcher. [FP16](destinations-fp16.csv) · [BF16](destinations-bf16.csv)

| Input dtype | int32 Graph (µs) | Group-u16 Graph (µs) | Segment-u8 Graph (µs) |
| --- | ---: | ---: | ---: |
| FP16 | 14.21 | 14.46 | 14.37 |
| BF16 | 14.23 | 14.46 | 14.39 |

For BF16 bcsstk17 at width 128, the adaptive RCM order reduced one-grid Graph time from 14.24 µs with natural order to 13.33 µs. For wiki-Vote the same change reduced it from 8.83 to 8.03 µs. The adaptive planner also ran against the historical unpruned implementation. Its harness checks the complete row permutation, band counts and proxy scores after every preparation. On this host the natural-order ca-GrQc plan improved from 260.62 ms to 28.95 ms. For cage12 with RCM the medians were 1,631.11 ms and 1,638.19 ms. [bcsstk17](bcsstk17-one.csv) · [wiki-Vote](wiki-Vote-one.csv) · [Planner timings](adaptive-preparation.csv)

The wide one-grid benchmark stopped at a near-cancellation result in each dtype when the error exceeded its fixed tolerance. The rerun used benchmark revision `3512c6b`. This revision uses the existing FP64 reference and product-magnitude-scaled error bound at every feature width, matching the adaptive-order and destination benchmarks. Both dtypes passed at widths 256, 512 and 1024, before and after input mutation. The maximum error was 5.90 units of FP32 epsilon times the sum of product magnitudes, inside the bound of 8. At FP16 width 1024, the bcsstk17 Graph medians were 76.58 µs separate and 76.31 µs one-grid. [FP16 wide sweep](one-grid-fp16.csv) · [BF16 wide sweep](one-grid-bf16.csv)

## CSR SpMM and native BlockSmith

For FP16 wiki-Vote at output width 137, binding the grouped SpMM launch reduced median host enqueue time from 39.49 to 14.51 µs. CUDA Graph time was 46.31 µs for the original launch and 46.37 µs for its prebound counterpart. Both paths reuse the same output and passed exact changed-input replay checks. [FP16](spmm-launch-fp16.csv) · [BF16](spmm-launch-bf16.csv)

The pinned BlockSmith driver built for SM89 and its packed representation reconstructed the padded CSR for all four fixtures. Its FP16 kernels passed the author's tolerance check in **98 of 120** calls. All 22 calls with mismatches occurred on wiki-Vote, with up to 23 elements flagged in one call. The native harness uses FP16 accumulation, generated dense inputs and the author's timing and correctness conventions. The cuSPARSE/Triton suite uses FP32 accumulation and fixed matching inputs. On FP16 bcsstk17 at width 128, the prepared Triton bucket kernel measured **9.57 µs** in Graph replay, cuSPARSE ALG3 measured **14.37 µs**, and the project CSR kernel measured **28.03 µs**. Those are medians across three seed medians with setup excluded. [Native results](blocksmith/results.csv) · [Build and fixture hashes](blocksmith/environment.json) · [cuSPARSE/Triton suite](spmm-suite/summary.csv)

[Correctness checks](correctness.log) · [Input checksums](fixtures.sha256)
