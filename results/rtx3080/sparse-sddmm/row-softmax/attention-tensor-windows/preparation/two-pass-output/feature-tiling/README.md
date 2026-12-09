# Feature-tiled fused CSR softmax survey

[한국어](README.ko.md)

We tested whether smaller QK feature tiles let the row kernel compute scores and normalize in a single launch for rows that trigger the full-width fallback. The RTX 3080 inputs used width-79 BF16 Q/K and width-67 BF16 V. The two masks had maximum degrees 893 (wiki-Vote) and 504 (ca-AstroPh). Each variant wrote probabilities and ran the same CSR SpMM with caller-provided output. The separate baseline used the existing in-place score normalization.

We compared uniform feature tiles 16 and 32 and a degree-band variant. The band variant picks the minimum of padded width 128 and 16,384 divided by the padded degree. Each of three independent seeds used 11 shuffled CUDA Graph timing rounds. Sampled reference rows included the eight longest rows. FP64 probability/output checks and changed-input replay both passed at the benchmark tolerances.

| Mask | Uniform 16 | Uniform 32 | Degree-band variant |
|---|---:|---:|---:|
| wiki-Vote | −24.30% | −55.63% | −103.44% |
| ca-AstroPh | 4.61% | 2.02% | −46.04% |

Values are median paired latency reductions over the separate baseline. Peak extra allocation was equal because the existing baseline already reuses its score allocation. Nsight on wiki-Vote showed one fused normalization kernel replacing the sampled dot and normalization launches. Its median was 226.23 µs for tile 16 and 386.31 µs for the band variant. The separate dot and normalization medians were 150.19 and 22.37 µs. CSR SpMM followed all variants. A smaller launch count alone did not predict a faster path, and neither feature-tiling rule is enabled in production.

All GPU runs were serialized under the shared RTX 3080 lock. Windows telemetry was not continuously recorded. The Nsight uniform captures came from an earlier pass with the same masks and seed, before adding the degree-band timing candidate.

[Paired timing summary](summary.csv) · [Nsight kernels](nsys-kernels.csv)

Run [bench.py](bench.py) with `--band-tiling` and seeds 1–3 for each mask while holding the shared lock. Use `--profile separate`, `--profile tile16`, `--profile tile32`, or `--profile band` for individual captures.
