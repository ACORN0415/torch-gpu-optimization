# CTA grid order for fixed-order IEEE Linear on RTX 3080

[한국어](README.ko.md)

The benchmark holds the packed weights, tile shape (16×128×16, two warps), 512-element K spans, output buffers, and FP32 reducer fixed. Three variants permute the CUDA grid axes, using row → column → split, row → split → column, or column → row → split as the logical x → y → z order. A fourth linearizes the original order on one CUDA grid axis. These are index mappings. CUDA decides how CTAs are physically assigned and scheduled. The experiment was motivated by work on sensitivity to wave occupancy and tile counts. [WaveTune](https://arxiv.org/html/2604.10187) · [Stream-K](https://arxiv.org/html/2301.03598)

All four mappings visit every output tile and K partition once. The validation compared every exposed partial and final-output bit and checked sampled columns against FP64. Complete CUDA Graph replay passed after changing activations. Warmed calls added zero PyTorch allocated bytes, and all variants used the same split scratch. The producer-only times were measured in separate captures, so subtracting a producer median from a complete median would mix independent samples.

## RTX 3080 results

The pilot used five shapes, two dtypes, and two seeds with normal data. The second session used 11 shapes, two additional seeds and uniform data. Each latency reduction is the median of paired CUDA Graph reductions against the row → column → split grid. Positive numbers favor the alternate mapping. Conditions are counted once per shape, dtype and seed.

| Complete Graph comparison | Row, split, column | Column, row, split | Linearized original |
|---|---:|---:|---:|
| Pilot, all 20 | −0.77% | −2.09% | −0.19% |
| Second session, 16 single splits | 0.16% | −8.16% | 10.51% |
| Second session, 28 multiple splits | 0.94% | −0.03% | 2.16% |

The flat grid won 12 of 16 single-split cases in the second session. It shortened the median complete Graph time for `12×4353×384` from 24.08 to 21.06 µs. At `12×4481×417`, it increased the median from 24.67 to 27.55 µs. The tested single-split cases used a forced 128-column tile on aligned weights. The production dispatcher can choose a different tile on the same inputs. The results leave production scheduling unchanged.

Nsight Systems captured 32 BF16 Graph launches per mapping. On `12×4353×384`, the producer median was **26.147 µs** for the original 3D order and **22.642 µs** for the flat grid. On `12×6145×3073`, they were **68.614 µs** and **70.007 µs**, respectively. The row → split → column mapping took **66.854 µs** for that producer. The reducer contribution is reported separately in the profiles.

[First session](cta-order-pilot.csv) · [Second session](cta-order-holdout.csv) · [Nsight kernel summaries](profile/)

## Reproduce

Run the benchmark from the source checkout. The two recorded manifests identify the exploratory script used for the original measurements. The checked-in harness uses the same kernel and sampling and additionally verifies producer-only Graph replay.

```bash
module=torch_gpu_optimization.linear.benchmarks.linear_ieee_cta_order_bench
python -m "$module" --check-mapping
python -m "$module" --shapes 12x6145x3073 15x7425x3089 17x6145x3073 32x4096x4096 12x4353x384 \
  --dtypes fp16 bf16 --seeds 19 47 --out cta-order-pilot.csv
python -m "$module" --shapes 12x4224x1024 12x4352x1024 12x4480x1024 9x4097x384 \
  12x4353x384 12x4481x417 15x4609x496 12x4353x513 12x6145x3073 17x6145x3073 32x4096x4096 \
  --dtypes fp16 bf16 --seeds 29 53 --distributions uniform --pitches aligned \
  --calls 48 --rounds 11 --order-seed 2027 --out cta-order-holdout.csv
```

For Nsight Systems, use `--shapes 12x4353x384 --dtypes bf16 --seeds 29 --pitches aligned --distributions uniform --phases complete --profile flat-row-column-split` under CUDA Graph node tracing and the CUDA profiler API capture range. Other profiled mappings were `row-column-split` and `row-split-column`.
