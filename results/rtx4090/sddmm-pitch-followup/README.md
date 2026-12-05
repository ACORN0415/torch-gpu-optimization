# RTX 4090 pitched SDDMM, INT8 and narrow SpMM

[한국어](README.ko.md) · [Reproduction commands](reproduce.md)

Measured on 2026-12-05 on one GeForce RTX 4090 (SM89), at source revision `ad556bca1942901b5ec9d199b6124746bf61368d`. The runtime was driver 560.28.03, Python 3.10.12, PyTorch 2.14.1+cu126, Triton 3.8.0, NumPy 2.2.6 and SciPy 1.15.3. The GPU also ran other CUDA workloads. Device utilization was at least 95% in 188 of 263 samples during the main sweeps, including samples at 100%. Compare paired variants within the same runs. Absolute latencies describe this shared device. [Device telemetry](telemetry.csv) · [Fixture checksums](fixtures.sha256) · [Run status](status.csv)

## GEMM and SpMM producers writing pitched features

The GEMM and SpMM producers each write two FP16 or BF16 feature matrices. SDDMM consumes those features and writes to the original CSR edge order. The three measured workflows produce contiguous features, write directly to 16-element pitched rows, or produce contiguous features and copy both matrices into pitched views. Timing covers both producers, any copies, and SDDMM. The benchmark interleaves nine CUDA Graph rounds with 32 calls per round. The comparison takes the fastest measured consumer geometry for each layout in each matched condition. [RTX 3080 protocol](../../rtx3080/sparse-sddmm/producer-pitch/) · [Primary](producer-primary.csv) · [Held-out](producer-heldout.csv)

| bcsstk17 workload | Contiguous | Direct pitch | Copy to pitch |
| --- | ---: | ---: | ---: |
| GEMM, width 79 | 71.02 µs | 31.40 µs | 74.97 µs |
| GEMM, width 257 | 146.67 µs | 140.82 µs | 156.04 µs |
| SpMM, width 79 | 75.86 µs | 74.06 µs | 79.26 µs |

Each cell is the median across four matched conditions covering two input dtypes and two seeds. Direct pitch beat the contiguous route in 36 of 36 GEMM and 29 of 36 SpMM cases. On held-out conditions it led contiguous in 5 of 9 GEMM and 4 of 9 SpMM cases. The primary and held-out maximum scaled replay error was 3.07 FP32 epsilon units relative to the sum of product magnitudes. The maximum sampled relative RMS difference versus the contiguous workflow was 4.74e-7. In a separate bcsstk17 run, the width-79 GEMM medians were 39.91 µs contiguous and 31.24 µs pitched. At width 257, the same comparison changed from 146.67 versus 140.82 µs to 84.42 versus 89.42 µs.

The matched Nsight captures used BF16 bcsstk17 with fixed consumer geometry. Across 128 calls, each staged route emitted 256 copy kernels and both direct routes emitted zero. No device-to-device memcpy activity was recorded within the capture ranges. [Repeat data](producer-repeat.csv) · [Nsight summaries](profile/) · [Profile telemetry](profile-telemetry.csv)

## Rowwise INT8 and fused input packing

Prepared INT8 quantizes both inputs before measurement. Dynamic variants include quantizing the two inputs and computing sampled dots. Quantized arithmetic is checked against FP64 dots of the integer inputs and applied row scales. Quantization error is measured against the original generated features. [Matching protocol](../../rtx3080/sparse-sddmm/rowwise-int8/) · [Primary](int8-primary.csv) · [Held-out](int8-heldout.csv)

For bcsstk17 at width 512, the medians of four matched conditions were **73.90 µs** for floating point, **22.90 µs** for prepared INT8 and **73.40 µs** for dynamic INT8. Each condition used its fastest in-sweep configuration. Prepared INT8 was faster in 21 of 48 primary conditions, and dynamic INT8 in 4 of 48. Row scales included, prepared feature storage at that width fell from 22,474,752 to 11,325,168 bytes. A width-512 repeat measured 69.96 µs floating point, 22.71 µs prepared, and 67.00 µs dynamic. [Repeat](int8-repeat.csv) The primary relative RMS error for prepared INT8 against the original floating-point inputs ranged from 0.85% to 1.08%.

On the width-79 FP16 bcsstk17 tight-packing control, the K32 two-launch quantizer pipeline took **32.42 µs**. Fusing quantization with the same tight output layout took **26.93 µs**. Writing aligned quantized rows with the same one-launch, four-row packer took **18.26 µs**. These medians are across two seeded cases and separate the effect of launch fusion from the effect of pitch. The aligned route includes the packing and the sampled dot. [Pitch sweep](pitch-primary.csv) · [Held-out pitch](pitch-heldout.csv) · [Matched tight control](pitch-tight.csv)

## Bitmap destinations and CPU plan preparation

The bitmap and explicit representations passed 96 CUDA bitwise comparisons, including changed-input replay, and 18 CPU plan equivalence cases. The CPU benchmark independently validates the explicit-to-compact and direct builders with the same selected representation. For bcsstk17 at cutoff 64 without panel columns, direct bitmap preparation took 19.16 ms versus 21.54 ms when building the explicit map first. The two plans have identical logical storage. [CPU preparation](direct-prep.csv) · [Primary](bitmap-primary.csv) · [Held-out](bitmap-heldout.csv)

On bcsstk17 at cutoff 64, bitmap destination maps used 1,845,200 bytes versus 2,976,768 bytes for explicit maps. The full plan shrank from 3,450,046 to 2,318,478 bytes. The bitmap won 27 of 48 primary Graph comparisons against explicit, with a paired median reduction of 0.23%. The storage savings and the timing sensitivity are distinct effects.

## CSR SpMM, residual codecs and IEEE linear

The narrow natural CSR check passed 99 exact FP64 and changed-CSR Graph cases, as well as a flattened grid and large indices. The fixed-address comparison tested 80 conditions at widths 1–4 covering five matrices, two input dtypes and two seeds. The width-rounded tile led the previous public SM89 geometry in all 80. At BF16 width 2 on bcsstk17, the previous public geometry took 12.25 µs and the width-rounded tile took 3.98 µs. The new dispatch applies this tile on SM89 only for matching FP16/BF16 inputs at widths 1–4. The IEEE checks passed packed and row-major parity, aligned-weight padding guards, and short-K tile boundary replay. [Narrow CSR](csr-exact.csv) · [Small residual](residual-small.csv) · [Large residual](residual-large.csv) · [Aligned IEEE](ieee-interior.csv) · [Short-K IEEE](ieee-short.csv)

With the new public dispatcher, all 80 matched cases passed the FP64 and changed-input replay checks again. The public path led the prior 16-column control in all 80 conditions, with a paired median Graph reduction of **43.05%**. At BF16 width 2 on bcsstk17, the public path measured **4.06 µs** versus **12.46 µs** for the prior tile in the same sweep. The standalone 99-case correctness program also passed with the new dispatch. [Dispatch rerun](csr-ada-dispatch.csv) · [Dispatch telemetry](ada-csr-telemetry.csv)

For the 4096 × 4096 weight case at density 0.5, the row codec reduced median residual storage from 6,310,556 bytes packed to 5,454,799 bytes. The chunk codec used 5,183,514 bytes. The GPU benchmark compares complete products and validates FP16 bits for every variant before capture and after changing the right-hand side.

The aligned and short-K IEEE sweeps checked 20 and 28 conditions respectively, with zero recorded bit differences in outputs, replay and exposed FP32 partials. The SM89 default and forced layouts used distinct producer geometries. The forced 64-column, two-warp short-K tile led the default in 10 of 28 conditions. [CTA order cases](ieee-cta.csv) · [Correctness logs](correctness.log)

## Q/K projection before SDDMM

The Q/K benchmark ran at `9c312a6e77a88bcede2e40e8ce813734fa661dd5`, which adds packed shared-input projection before SDDMM. It compares two GEMMs with one BMM for independent inputs, and adds one GEMM with packed Q/K weights for a shared input. Times cover the complete projection-to-SDDMM path with preallocated outputs and packing excluded. Each family selects the fastest observed alignment and tail geometry per method in each matched condition. [Reference experiment](../../rtx3080/sparse-sddmm/producer-pitch/qk-projection/) · [Primary](qk-primary.csv) · [Held-out](qk-heldout.csv) · [Q/K telemetry](qk-telemetry.csv)

| Alternative to two GEMMs | Primary wins | Median paired reduction |
| --- | ---: | ---: |
| Independent input, BMM | 37/48 | 6.99% |
| Shared input, BMM | 42/48 | 6.64% |
| Shared input, packed GEMM | 48/48 | 35.79% |

For shared BF16 bcsstk17 with feature width 79, reduction width 128 and seed 43, two GEMMs took **27.70 µs**, BMM took **26.85 µs**, and packed GEMM took **21.34 µs**. The packed projection's separate device-side weight preparation took 9.22 µs. The packed route also led two GEMMs in all nine shared-input held-out cases. Its median paired reduction was 34.59%. The independent projection API checks passed, including changed-input replay and output buffer validation. For the BF16 width-79 shared-input profile, the two-GEMM, BMM and packed routes emitted two, one and one projection kernels per call, respectively. [Nsight summaries](profile/)
