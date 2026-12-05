# RTX 3080 grouped GEMM schedule and map reuse

This experiment compares the packed FP16 direct and mapped schedulers with identical tiles and preallocated output. The base sweep uses K=256, N=512, 8/32/128 groups, 64–8,192 rows, balanced/skewed/sparse routing, and two tile sizes. Three processes repeat each of 90 cases. CUDA-event graph replay records GPU elapsed time, and eager wall measurements time a batch of Python submissions followed by synchronization. The rebuilt path includes map allocation and construction. Isolated map build uses a preallocated map. The reused path receives a map built before timing and requires the same offsets.

| Schedule vs. direct | CUDA Graph wins | Median CUDA Graph latency change | Eager wins | Median eager latency change |
|---|---:|---:|---:|---:|
| Rebuild map per GEMM | 20/270 | +11.59% | 0/270 | +56.25% |
| Reuse a prebuilt map | 112/270 | +0.38% | 183/270 | −2.50% |

The isolated map build median was 11.73 µs under graph replay and 50.22 µs in the batched eager wall test. The median changes above are medians of per-process paired percentages.

## Include map construction and dispatch

The bundle benchmark pays for one map up front and issues several GEMMs with the same offsets, activations, and weights. It also measures a trial selector that uses only host-known shape and a caller-supplied reuse count. The eager timing includes that selection. CUDA Graph replay captures the choice once, so replay does not include Python selection overhead. The selected-versus-explicit timing difference is not an isolated estimate of branch cost.

At K=320, N=384 across 8/32 groups and 256/1,024/4,096 rows, 16-GEMM mapped bundles won 61/108 eager comparisons, with a 3.06% median latency reduction. The same bundles won 40/108 in graph replay, with a 3.32% median latency increase.

A focused run at K=256, N=512, eight groups and 1,024 rows found that 32-GEMM mapped bundles won all 18 eager comparisons with a 10.31% median reduction. The graph result was mixed (11/18 wins). These results measure synthetic same-input reuse. They do not measure discovering offset equality at runtime or reusing a map across independent operators.

The full packed GEMM suite passed for changed GPU offsets under graph replay, BF16, empty groups, and tile-boundary cases.

[Base sweep](schedule/) · [Bundle comparison](reuse/) · [Focused comparison](reuse-focus/)

The 32-call result was tested again with eight groups and 1,024 rows at K=320 and N=384. Explicit mapped bundles won 18/18 eager comparisons with a 5.10% median latency reduction. The trial selector won 16/18 with a 3.73% reduction, and the graph results were mixed (9/18 explicit wins, 8/18 selected wins). The tests support explicit reuse for the measured long eager bundles. Keep direct as the default when offsets change between GEMMs and leave the runtime policy unchanged. The caller can build a reusable plan with `build_tile_map(offsets, rows, block_m)` and pass it as `tile_map` to `grouped_gemm_mapped` only while the offsets, row count, and row tile stay the same.

Run `python -m torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench --out <directory>` for the base sweep. Add `--reuse-counts 1 2 4 8 16 --rows 256 1024 4096 --experts 8 32 --k 320 --n 384 --repeats 3 --iterations 4` for the wider bundle comparison. Each environment JSON records the arguments and versions for its run.

[32-call held-out comparison](reuse32-heldout/)
