# RTX 4090 CSR attention follow-up

[한국어](README.ko.md) · [Reproduction commands](reproduce.md)

Measured on 2026-12-07 on one shared GeForce RTX 4090 (Ada SM89), at `da87cffcec7f741097eae448823c187617a0242e`. The runtime used driver 560.28.03, Python 3.10.12, PyTorch 2.14.1+cu126, Triton 3.8.0, NumPy 2.2.6 and SciPy 1.15.3. Benchmarks use generated features with public and synthetic CSR masks. The CUDA Graph timings exclude one-time weight and mask preparation. Comparisons below are within matched conditions on this GPU. [Telemetry](telemetry.csv) · [Input hashes](fixtures.sha256) · [Run status](status.csv)

## Short-row QK tiles and long-row online attention

The short-row options change only the SIMT feature tile when the online path is active. Long streaming rows continue to use 16-feature chunks. Across 32 primary cases, tile 32 led tile 16 in 21 cases with a 0.28% median paired reduction. Tile 64 led in 14 cases with a 0.10% median regression. On ca-AstroPh with QK width 79 and the mixed launcher, the medians across two seeds were 87.58, 85.00 and 92.83 µs for tiles 16, 32 and 64 respectively. [Short-row sweep](short-qk.csv) · [Holdout](short-qk-heldout.csv)

The automatic long-row schedule selected online execution in six of the 24 public cases, where the padded degree and feature tile reached the whole-row boundary. All six improved, with a 35.31% median paired reduction. The table uses the median across two seeds.

| Public mask | QK width | Whole (µs) | Auto (µs) |
| --- | ---: | ---: | ---: |
| ca-AstroPh | 33 | 62.51 | 55.70 |
| email-Eu-core | 33 | 24.81 | 16.05 |
| wiki-Vote | 17 | 50.19 | 28.28 |

At degree 513 on the 2,048-row synthetic mask, the explicit online mixed route at width 33 measured 22.93 µs versus 26.73 µs for whole, and reduced incremental PyTorch peak allocation from 339,968 to 262,144 bytes. In the public email-Eu-core width-128 case, explicit online increased the median from 14.98 to 23.95 µs. [Public pairs](long-public.csv) · [Synthetic split and mixed pairs](long-mixed.csv)

## CTA placement and Tensor Core QK tail peeling

The high-degree-first variants permute CTA indices without changing output arithmetic. All output bits matched identity before and after changed-input replay. Public timings combine three masks, two QK widths, two warp counts and two seeds. The synthetic cases hold the mask size at 2,176 rows and vary how many rows carry a mix of degrees 96, 257 and 513.

| Workload | Cases | Cutoff 128 median change | Cutoff 256 median change |
| --- | ---: | ---: | ---: |
| Public masks | 24 | 9.06% faster | 8.70% faster |
| Synthetic, 17 long rows | 8 | 9.35% slower | 7.47% slower |
| Synthetic, 68 long rows | 8 | 10.84% slower | 10.59% slower |

Cutoff 128 won all 24 public pairs. Cutoff 256 won all eight bcsstk17 and all eight wiki-Vote pairs and lost all eight email-Eu-core pairs. Both cutoffs lost all 16 synthetic pairs with long rows. In the wiki-Vote width-17, two-warp profile, the identity and cutoff-256 captures each launched one mixed kernel per replay and had medians of 29.98 and 26.56 µs. [Public pairs](grid-public.csv) · [Synthetic pairs](grid-synthetic.csv)

Peeling the partial QK feature tile improved 35 of 36 primary pairs by a median 4.84%. The 127-feature cases improved by a median 9.17%. With BF16 output and width 65, the two held-out key-window sizes improved all six pairs each, with median reductions of 14.24% for the 64-key tile and 18.66% for the 128-key tile. The held-out width-17 and width-96 results were close to parity. Both launch modes passed the FP64 reference and exact before-and-after replay checks. [Primary](peel-primary.csv) · [64-key holdout](peel-64.csv) · [128-key holdout](peel-128.csv)

## Pitched projections and packed QKV

At cutoff 128, the public pitched-QK sweep formed no Tensor Core windows. Counting each fixture, width and seed once, the directly consumed packed Q/K path beat the copy route in all 12 cases with a 45.04% median paired reduction. The synthetic pitched-QK sweep uses both Tensor Core windows and SIMT work. Direct consumption led copying in all eight matched split and mixed cases with a 32.49% median paired reduction. [Public Q/K timings](pitched-qk.csv) · [Synthetic Q/K timings](pitched-qk-mixed.csv)

Packed QKV uses one shared-input GEMM. The direct path feeds its Q, K and V views into attention, and the V-copy control holds the packed projection and Q/K layout fixed. On the 32 synthetic pairs, the direct path led V-only copying in all 32 cases with a 15.57% median paired reduction. On the 24 unique public SIMT cases, it led V-only copying in all 24 with a 22.57% median reduction. Those counts use one split request per public case because the mixed request used the same SIMT fallback.

| Synthetic 2,048 rows, QK 79, V 65, seed 83, mixed request | Graph (µs) |
| --- | ---: |
| Three separate GEMMs | 24.89 |
| Packed GEMM and Q/K/V copies | 15.62 |
| Packed GEMM and V-only copy | 11.38 |
| Packed GEMM and direct consumption | 10.27 |

The direct path used the same 983,040-byte projection buffer as V-only copying and omitted its 266,240-byte staging buffer. [Synthetic QKV timings](packed-qkv-synthetic.csv) · [Public QKV timings](packed-qkv-public.csv)

Nsight captured 128 calls per mode for the same synthetic configuration. The V-only route launched 128 copy kernels (one per call), while the direct route launched zero. Both launched one projection and one mixed attention kernel per call. [V-copy profile](profile/qkv-packed-qkv-copy-v_cuda_gpu_kern_sum.csv) · [Direct profile](profile/qkv-packed-qkv-direct_cuda_gpu_kern_sum.csv)

### Alignment and projection precision

The alignment sweep covers 40 fixture, width and seed combinations. The table shows median paired changes against 16-element block and row alignment. Buffer bytes include both packed weights and projection output. The main suite disables reduced-precision BF16 reduction.

| Block / row alignment | Graph latency | Combined bytes | Faster pairs |
| --- | ---: | ---: | ---: |
| 1 / 1 | +61.10% | −16.69% | 0/40 |
| 1 / 8 | +36.37% | −14.70% | 4/40 |
| 8 / 8 | +8.37% | −8.90% | 7/40 |
| 32 / 32 | +0.88% | +22.50% | 12/40 |

The largest sampled absolute difference from the independent projected FP64 reference was 0.00150 initially and 0.000140 after replay. Enabling reduced precision on the single 512-row diagnostic (QK 79, V 19, seed 57) passed on all five layouts. The projection-induced maximum absolute difference was 7.47e-6 for every layout, matching the corresponding disabled-precision case. [Alignment sweep](qkv-alignment.csv) · [Reduced-precision diagnostic](qkv-reduced-diagnostic.csv)

The standalone GPU harness passed 56 pitched attention and Graph cases, eight reordered grid comparisons, and 14 invalid-input checks. The timing harnesses also check FP64 references after changing inputs and replaying with poisoned output buffers. [Correctness](correctness.log) · [Nsight summaries](profile/) · [Profile telemetry](profile-telemetry.csv)
