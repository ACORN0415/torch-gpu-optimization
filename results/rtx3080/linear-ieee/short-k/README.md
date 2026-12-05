# SM86 short-K packed IEEE Linear

[한국어](README.ko.md)

For FP16 or BF16 weights packed tightly in K-by-N order on SM86, `prepare_linear_ieee` uses a two-warp tile with `split_k=512` at M=17–64, N=3,584–12,288 and K=256–512 when both input pitches match the logical row width. It uses 16 activation rows and 32 output columns per CTA, or 64 output columns when M>32 and N≥6,144. Both variants keep 16 features per reduction tile and the same FP32 FMA order. They write directly to the FP32 output because one K span covers the operation. Weight storage is unchanged, and both the baseline and the new path use zero split scratch for the selected shapes.

## RTX 3080 results

The final run used 18 new shapes, FP16 and BF16 weights, and two new seeds with uniform data. Forty-four of its 72 conditions enter the new policy. Per-condition Graph latency reductions are paired against the former production tile, `triton-32x16-w4`, which uses the same input layout and arithmetic in the selected range. The native comparison uses the existing pinned CUTLASS SIMT bridge on the same data and K span.

| Final run, 44 selected conditions | New policy faster | Paired median latency reduction |
|---|---:|---:|
| CUDA Graph vs previous Triton tile | 44/44 | 22.74% |
| CUDA Graph vs CUTLASS SIMT | 21/44 | −0.65% |
| Eager wall vs previous Triton tile | 28/44 | 16.16% |
| Eager wall vs CUTLASS SIMT | 9/44 | −11.71% |

| M × N × K | Previous Graph | New Graph | CUTLASS SIMT Graph |
|---|---:|---:|---:|
| 17 × 3584 × 256 | 12.07 µs | 9.65 µs | 10.42 µs |
| 30 × 6656 × 448 | 36.02 µs | 27.11 µs | 29.10 µs |
| 56 × 11008 × 384 | 87.21 µs | 58.80 µs | 59.74 µs |
| 64 × 12288 × 511 | 134.31 µs | 86.38 µs | 85.10 µs |

The median reduction in Graph latency was 25.80% for the 52 selected conditions in the earlier held-out tile sweep. The row sweep found additional gains from BM32 on some shapes. For example, at `25×4353×384` it took 17.02 µs versus 18.21 µs for the chosen BM16 tile in that sweep. The final sweep also found cases where the wider row tile lost, so the production rule retains BM16. The row sweep used the pre-change kernel at `628cf72` with benchmark code later committed at `f6eb065`. Their source hashes are recorded in the manifest.

All 72 conditions in the final run passed sampled FP64 checks and matched the full reference output bit for bit, including after changing the activation and replaying the graph. All exposed partials matched the fixed Triton comparator. The separate API test covers both dtypes on the selector boundaries and compares against row-major IEEE Linear. Eager wall times include Python dispatch and varied across inputs. For the selected shapes, short-K tuning reduces CUDA Graph latency without increasing explicit workspace.

Nsight Systems recorded 32 BF16 Graph launches per method. At `24×4096×512`, the kernel fell from **25.700 to 21.169 µs**, with the same 2×128 grid and 128→64 threads per block. CUTLASS took **22.274 µs**. At `56×11008×384`, the new path went from **88.555 to 60.359 µs**, with the grid shrinking from 4×344 to 4×172 and the block from 128 to 64 threads. CUTLASS took **61.700 µs**. Each path used a single kernel. [Launch geometry](profile/launch.csv)

[Final CSV](short-k-production.csv) · [Training CSV](short-k-training.csv) · [Held-out CSV](short-k-heldout.csv) · [Row tile CSV](short-k-row-sweep.csv) · [GPU correctness](correctness.txt) · [Nsight](profile/)

## Reproduce the final run

Use the [pinned CUTLASS comparator build](../cutlass-simt/README.md#reproduce) and the repository's source environment. Set `library` to the comparator shared-object path. The accompanying JSON files contain all run parameters, revisions and source hashes.

```bash
module=torch_gpu_optimization.linear.benchmarks.linear_ieee_cutlass_bench
python -m torch_gpu_optimization.linear.checks.linear_ieee_check
python -m "$module" --library "$library" --dtypes fp16 bf16 \
  --methods triton-policy triton-32x16-w2 triton-64x16-w2 triton-32x32x16-w4 \
  --shapes 6x3072x192 15x5632x496 17x3583x256 17x3584x256 18x4095x512 21x4351x255 21x4351x256 \
  24x2816x384 29x5377x352 30x6656x448 33x6143x512 33x6144x512 39x6145x496 56x11008x384 \
  64x12288x511 65x8192x511 32x4097x513 63x4096x384 \
  --seeds 107 131 --distribution uniform --calls 48 --order-seed 671 --out short-k-production.csv
```

For Nsight Systems, use `--shapes 56x11008x384 --dtypes bf16 --seeds 107 --distribution uniform --profile triton-policy` in place of the CSV run arguments, with CUDA profiler API capture and CUDA Graph node tracing. The other profiled methods are `triton-32x16-w4` and `cutlass-simt`.
