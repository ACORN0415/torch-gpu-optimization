# Sync-free packed FP16 grouped GEMM (SM86 prototype)

Independent Claude prototype for the [grouped GEMM plan](plan.md). The coordinator ran the full correctness suite on RTX 3080 and recorded [benchmark results](../../results/rtx3080/claude-grouped-gemm.csv).

Files:
- [`grouped_gemm.py`](../../src/torch_gpu_optimization/grouped/reference/grouped_gemm.py): kernels and wrappers. It uses the `grouped_mm` contract: `a [M,K]`, `b [E,K,N]` with any strides, and int32 GPU `offs` holding cumulative row ends.
- [`grouped_gemm_reference_check.py`](../../src/torch_gpu_optimization/grouped/checks/grouped_gemm_reference_check.py): correctness tests, a BF16 check, and a CUDA Graph replay with changed offsets.
- [`grouped_gemm_reference_bench.py`](../../src/torch_gpu_optimization/grouped/benchmarks/grouped_gemm_reference_bench.py): timing for the packed-input comparators.

## Run (coordinator, sequentially)

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p results/local/grouped-reference
cd results/local/grouped-reference
../../../.venv/bin/python -m torch_gpu_optimization.grouped.checks.grouped_gemm_reference_check
../../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_reference_bench --quick --csv quick.csv
../../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_reference_bench --csv full.csv          # larger sweep
../../../.venv/bin/python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_reference_bench --cold --csv cold.csv   # working set > L2
```

CPU-only logic check, already passed with no GPU. The first command installs numpy, which the Triton interpreter needs, in a local folder. The shared venv is not modified.

```bash
../../../.venv/bin/python -m pip install --target .interp-deps numpy
CUDA_VISIBLE_DEVICES= TRITON_INTERPRET=1 PYTHONPATH=".interp-deps:$PYTHONPATH" \
  ../../../.venv/bin/python -m torch_gpu_optimization.grouped.checks.grouped_gemm_reference_check
```

Interpreter result: all 34 FP16 cases passed for `direct`, `mapped-gpu` and `mapped-cpu`. The cases cover E of 8, 16 and 64, balanced, skewed and half-empty routing, and empty experts in the first, middle and last positions. They also cover all-empty routing, odd M, N and K, tile boundaries, `offs[-1] < M` with uncovered rows checked as untouched, and both B layouts. The GPU-built and CPU-built tile maps matched exactly. BF16 and graph replay were skipped because the interpreter computes BF16 `tl.dot` incorrectly: a 16×16 probe with FP16 is correct, and BF16 copies are correct. Both of those checks need the GPU.

## Design

There are two schedulers. Both have a fixed grid of `(E + floor(M/BM)) × ceil(N/BN)` CTAs, use one GEMM tile body, and add a GROUP_M swizzle.

1. **direct (slot search)**: expert e owns slots `s_e = floor(a_e/BM) + e` through `s_{e+1}-1`. That count, `floor(a_{e+1}/BM) - floor(a_e/BM) + 1`, is always at least `ceil(len_e/BM)`. Each CTA does one vector load of all E offsets and computes `expert = count(s_e <= slot) - 1`, with no loop or binary search. Tiles start at `a_e` and are not BM-aligned, so each expert uses exactly `ceil(len/BM)` tiles. Excess slots return after the lookup.
2. **mapped (GPU tile map)**: a single-launch Triton kernel runs `tl.cumsum` over the per-expert tile counts. It writes `(expert, row_start)` for every real tile at the front of a map with the same number of slots, and `-1` for the rest. The GEMM CTA then does one O(1) load. Passing a map built on the CPU (`build_tile_map_cpu`), uploaded once and reused, gives the static-routing control.

Masking: A and B loads clamp masked rows and columns to valid addresses and mask only K, and the store masks M and N. FP16 or BF16 operands accumulate in FP32 through `tl.dot`. Pointer offsets are int64. Out-of-range offsets are clamped on the device.

## Tradeoffs to check with measurements

- **Lookup cost vs. map build**: `direct` costs each CTA about E×4 bytes of loads, mostly L1/L2 hits, plus a reduction over BLOCK_E of at least 16. `mapped` costs one extra launch, about 3–5 µs on SM86, plus two small allocations per call. The bench separates `mapped_pre` and `map_build` so lookup and build cost can be read independently. Expect `direct` to win at small M, where launch overhead dominates, and the two to tie at large M.
- **Excess CTAs**: there are at most E excess row slots, each multiplied by the number of N tiles. In decode-sized cases, for example E=64 and M=128 with BM=64, that is 66 slots for at most 64 real tiles. With E=8 and M=16384 the excess is negligible. In `direct` the excess CTAs are spread through the grid, while `mapped` puts them in the tail wave, where they exit after a single load. That ordering may matter for wave quantization on 68 SMs.
- **Unaligned tiles**: tiles start at `a_e`, so A tile reads are not 64-row aligned. This saves padding tiles, but row addresses are only aligned to K×2 bytes. That is harmless when K is a multiple of 8, and the "odd dims" cases (K=1000/1416) are where vectorization could drop.
- **Fixed config**: there is no autotuning (BM64/BN128/BK32, 4 warps, 3 stages), because BM changes the grid formula and the map size, and autotuning during capture is unsafe. A sweep should tune per (K, N) offline and pass `config=`. BM=16 or 32 would cut the padding waste on small experts at decode.
- **Contract risks**: `offs` must be non-decreasing, and checking that would need a sync, so it is not checked. If it is violated, the slot search can pick the wrong expert, but nothing goes out of bounds because of the clamping. Rows at or beyond `offs[-1]` are left untouched, as in `grouped_mm`. BLOCK_E is `next_pow2(E)` and is fine up to about 1024 experts.
- **Comparator caveats**: `eager` receives host offsets for free, so it measures the GEMMs only. A real router would add a D2H sync. `grouped_mm` on SM86 includes the pageable D2H copy, which is the diagnosed fallback cost and not a win over an equivalent kernel. Graph rows replay `direct` and `mapped` only, because `grouped_mm` and `eager` are not capturable with changing offsets.

## Not done (left for later)

- The Triton tutorial device-scheduled grouped GEMM and padded `bmm` with and without `torch.compile` are not included as comparators.
- The bench does not cover BF16, a sweep over tile configs, or a layout/alignment sweep beyond `[E,N,K]` storage.
- Step 2 of the plan (gather fusion and the vLLM fused MoE comparison) is not started.
