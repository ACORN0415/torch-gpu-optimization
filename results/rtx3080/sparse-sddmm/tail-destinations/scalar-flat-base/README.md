# Scalar flat-queue base load

[한국어](README.ko.md)

Each flat CTA covers 4, 8, 16 or 32 contiguous entries aligned to the tile width. It therefore uses a single group base. The prototype loads that base with a scalar address derived from the CTA ID. The segmented decoder and packed bytes are identical. [Exact prototype patch](kernel.patch)

The prototype passed the 24-case RTX 3080 correctness check, including changed-input CUDA Graph replay. We measured FP16/BF16 at widths 79 and 128 on mixed:1024, email-Eu-core and wiki-Vote, with three seeds and both grid policies. The reference is the original compression measurement, restricted to these same conditions. Both sessions compare compact with their own int32 control.

| Input | Graph cost of original compression | Graph cost with scalar base | Normalized Graph benefit |
| --- | ---: | ---: | ---: |
| FP16 | +2.109% | +2.241% | 0.136% |
| BF16 | +2.233% | +2.250% | 0.063% |

The cost columns are separate medians of same-session ratios. The benefit column first pairs the two session ratios per condition and then takes the median. These gains were small relative to the variability and the compression cost. The prototype stays as a reproducible experiment. [Comparison data](paired.csv) · [FP16 candidate](fp16.csv) · [BF16 candidate](bf16.csv)

To rerun, apply `kernel.patch` in a scratch checkout of the benchmarked source. Use the [parent commands](../README.md#reproduce) with `--fixtures mixed:1024 email-Eu-core.txt.gz wiki-Vote.txt.gz --widths 79 128` in both checkouts.
