# CTA order in mixed CSR attention on RTX 3080

[한국어](README.ko.md)

The identity grid assigns the smallest block indices to Tensor Core windows, then assigns indices to SIMT CSR bands in ascending padded-degree order. The `heavy_first_degree` option gives the residual suffix with padded degree at least 128 or 256 the smallest indices. Tensor Core and CSR tiles retain their local IDs and their arithmetic. Empty-row fill stays at the same physical block indices. The launch retains its shape and needs no additional device data. When the cutoff matches no rows, the identity specialization is reused. CUDA can schedule blocks in any order. [CUDA programming guide](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#thread-hierarchy)

Tessera measures the effect of task organization with physical tile mapping held fixed. DF-GNN discusses work imbalance from high-degree nodes. This experiment isolates one CTA-index permutation within an existing Triton grid. [Tessera ablation](https://arxiv.org/html/2609.25869#A6.SS4) · [DF-GNN](https://proceedings.mlr.press/v269/liu25a.html)

The paired experiment compares identity with both degree cutoffs on identical masks, BF16 feature buffers, FP32 outputs, warps and tile sizes. It checks exact FP32 bits for all output elements before and after CUDA Graph replay with changed input and poisoned output. FP64 reference checks also cover up to 64 random plus eight longest rows. Timings are medians of 11 shuffled rounds, each with two replays of a 32-call Graph. Allocator peak excludes pre-existing plan and input allocations.

```sh
export PYTHONPATH="$PWD/src"
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_grid_order_bench \
  --matrices results/local/spmm-matrices/{email-Eu-core.txt.gz,wiki-Vote.txt.gz,bcsstk17.tar.gz} \
  --widths 17 33 --value-widths 32 --seeds 57 83 --warps 2 4 --pitched --out /tmp/cta-public.csv
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_grid_order_bench \
  --synthetic 2176 --long-rows 0 17 68 --degrees 96 257 513 --mix-degrees \
  --widths 17 33 --value-widths 32 --seeds 57 83 --warps 2 4 --pitched --out /tmp/cta-synthetic.csv
```

The table reports median paired CUDA Graph reductions against identity on the shared RTX 3080. Negative reductions are regressions. Both cutoffs had the same warmed incremental allocator peak as identity in every measured condition.

| Workload | Pairs | Cutoff 128 | Wins | Cutoff 256 | Wins |
|---|---:|---:|---:|---:|---:|
| Three public masks, two warp counts | 24 | 10.6% | 24 | 12.5% | 24 |
| wiki-Vote, two additional seeds | 4 | 16.8% | 4 | 22.5% | 4 |
| Synthetic, 17 long rows | 14 | −6.4% | 0 | −8.3% | 0 |
| Synthetic, 68 long rows | 14 | 13.2% | 14 | 11.4% | 13 |

Across three independent processes, both cutoffs improved in all 24 repeated public comparisons on wiki-Vote and email-Eu-core. The per-process median reductions ranged from 12.0% to 13.6% for cutoff 128 and 16.7% to 17.6% for cutoff 256. The synthetic table combines the main run and three process repeats. The 17-row and 68-row distributions used mixed degrees 96, 257 and 513. A no-op cage12 or ca-GrQc comparison differed by at most 1.43%. Zero, equal and peaked feature tests with 29 long rows also passed exact replay checks. The cutoffs are opt-in because performance depends on the mask and the number of long rows.

The full GPU check passed 56 pitched-attention and Graph cases, eight reorder cases and 14 invalid-input checks. An independent CPU review enumerated 7,150 grid shapes and compared 12 mixed-window output combinations bitwise.

[Public pairs](main-public.csv) · [Synthetic pairs](main-synthetic.csv) · [No-op controls](main-control.csv) · [Wiki holdout](wiki-holdout.csv) · [Environment](environment.txt)

Nsight Systems recorded one mixed kernel per call and 128 calls per timing capture. On wiki-Vote at widths 17 and 32 with two warps, kernel medians were 53.28 µs for identity, 44.10 µs for cutoff 128, and 40.51 µs for cutoff 256. All three reported 2,142 blocks, 64 threads per block, 128 registers per thread and 16 KiB dynamic shared memory. On the 68-long-row synthetic workload, medians were 25.97, 22.21 and 22.56 µs. The synthetic variants compiled with 138 registers per thread versus 137 for identity. Nsight Compute was denied hardware performance counter access in this environment, so occupancy efficiency and memory traffic were unavailable. [Launch metadata](nsys-launch.csv) · [Wiki identity](wiki-identity-kernel.csv) · [Wiki cutoff 256](wiki-heavy-256-kernel.csv) · [Synthetic identity](synthetic-identity-kernel.csv) · [Synthetic cutoff 128](synthetic-heavy-128-kernel.csv) · [Counter access log](ncu-wiki-identity.log)

The ca-AstroPh holdout covered eight pairs at two QK widths with auto and explicit online remainder scheduling. Cutoff 128 improved five pairs and cutoff 256 improved six. Both won every width-33 pair and regressed both width-17 auto pairs. The median width-17 auto regression was 5.7% for cutoff 128 and 4.9% for cutoff 256. [ca-AstroPh holdout](astro-holdout.csv)
