# Grouped GEMM on Ampere

Target forward-only PyTorch on RTX 3080 (SM86). Expert weights share K and N; the input rows M vary by expert. Use FP16 inputs and outputs with FP32 accumulation. Test BF16 separately.

## Verified baseline

Run `.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_mm_probe`. On PyTorch 2.14.1+cu126 the FP16 result matched the per-expert reference, and profiling with two experts showed a pageable device-to-host offset copy followed by two GEMM launches. CUDA Graph capture failed at the copy. The public CUDA wrapper also rejected CPU offset tensors in a separate check. Treat this as the SM86 compatibility fallback. Comparing against it diagnoses the fallback cost; it does not establish a win over existing grouped kernels.

## Implementation order

1. Keep dynamic routing offsets on the GPU. For expert e starting at row a_e and tile height B, its first row slot is s_e = floor(a_e/B) + e. Launch E + floor(M/B) row slots. A CTA searches s_e on-device, uses tl.dot with FP32 accumulation, and skips excess slots and masks partial M, N and K tiles. Test zero-length experts and changed offsets at fixed input shape under CUDA Graph replay. Compare lookup and excess CTA costs against a compact GPU-built tile map. A reusable CPU-precomputed map is a static-routing control.
2. Consider gathering token rows inside GEMM only after measuring the packed-input path. Compare with vLLM's existing Triton fused MoE path, isolate gather savings and, for duplicate token assignments, preserve output per assignment. Specify any subsequent combine separately.

## Comparators and controls

- Packed-input tests: eager per-expert GEMM, native grouped_mm, genuine device-scheduled non-TMA [Triton grouped GEMM](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html), and padded bmm with and without compilation. Verify native and compiled dispatch on the pinned build before interpreting timings.
- Route-to-output tests: include offsets or map creation, packing, padding, uploads, reorder, and output extraction where required. Add [vLLM fused MoE](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py) when assessing gather fusion, with matched output and dtype. Report availability and explicit differences in contracts.
- Sweep 8–64 experts, low-to-high token counts, balanced and skewed routing, empty experts, odd dimensions, layout/alignment, and tile boundaries. Match FP16 output against a float32 reference with TF32 disabled and reduced-precision FP16 reduction settings controlled. Use fixed seed, predeclared tolerances, and separate compilation and autotuning costs. Measure synchronized wall time, CUDA events, and peak allocated bytes above the same input baseline. Report repeat medians and spread, and compare reused buffers with working sets larger than L2.

## Research context

- [Olmo-core, 2026](https://arxiv.org/abs/2611.18956) uses GPU-resident routing metadata and device-scheduled grouped GEMM in a B300 training stack.
- [MonoMoE, 2026](https://arxiv.org/abs/2609.04244) gives motivation for checking token-tile padding and memory traffic in low-batch MoE decoding.
- [Irregular batched GEMM, 2025](https://www.sciencedirect.com/science/article/abs/pii/S138376212500013X) motivates measuring tile-level load imbalance across shapes.
- [Least-Loaded Expert Parallelism, 2026](https://arxiv.org/abs/2601.17111) and [tile-level signaling, 2026](https://arxiv.org/abs/2607.19539) study multi-GPU imbalance and communication overlap.

## Prototype measurements

Run `.venv/bin/python -m torch_gpu_optimization.grouped.checks.grouped_gemm_test` from the repository root. To reproduce the preliminary benchmark, run `(cd results/rtx3080 && ../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench)`. The benchmark compares packed output on six synthetic input distributions with metadata prepared before measurement. Its padded bmm comparator includes Python pack and unpack operations. GPU memory figures are peak PyTorch allocated bytes above resident inputs, including the output. The timings use repeated inputs and include host dispatch and synchronization amortized over each batch. The shared benchmark includes a packed adaptation of the upstream Triton scheduler. The unmodified tutorial and vLLM gather-fusion comparison remain outside this benchmark.

The independent [Claude implementation](reference.md) adds vectorized direct lookup and a GPU-built tile map. The RTX 3080 correctness suite passed for FP16 and BF16, including both dynamic CUDA Graph variants. The [shared benchmark](../../results/rtx3080/grouped-gemm.csv) compares both implementations on eight matching cases. The main prototype uses 16×32 output tiles; the Claude variants use 64×128 tiles and share the same GEMM body. Comparisons between those prototypes therefore include tile and implementation differences, while comparisons between Claude's two dynamic methods include the cost of building the map on each call.

The [matched-tile CUDA Graph sweep](../../results/rtx3080/grouped-gemm-graph.csv) compares the direct and mapped variants with a persistent fixed-CTA scheduler adapted from the Triton tutorial, sharing the GEMM tile body. All paths passed reference checks after changing device offsets between replays.

## Gather fusion follow-up

The direct scheduler optionally reads input rows through a CUDA token-ID array. Repeated IDs remain separate assignments in the packed output. The [gather benchmark](../../results/rtx3080/grouped-gemm-gather.csv) compares the fused path with `index_select` followed by the same grouped kernel. It checks graph replay after changing IDs and group offsets. This isolates the materialized-gather cost. A full routed layer and vLLM comparison would also need matching routing, activation, and combine semantics.

The routed expert [forward implementation](../../src/torch_gpu_optimization/moe/moe_forward.py) extends gather fusion through SwiGLU, the down projection, and weighted combination. The [benchmark](../../results/rtx3080/moe-forward.csv) varies tile sizes and compares direct scheduling against building a tile map for the down projection. It separately measures prepared routing and prepares routing from device top-k IDs. The experiments leave schedule choice configurable pending broader validation.
