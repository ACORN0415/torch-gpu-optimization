# Opt-in automatic warp selection for mixed CSR attention

[한국어](README.ko.md)

`sampled_csr_attention_hybrid(..., remainder_warps="auto")` chooses four warps when the actual launch is mixed and online, the GPU is SM86, and the window and effective short-row QK tiles are both 32. The whole-row mixed launch and the split and CSR-only routes use two warps under this option. The API still defaults to two warps and accepts explicit counts of two and four.

The selector uses the actual dispatch decision. For example, requesting the auto remainder schedule does not imply an online launch. CPU dispatch probes checked SM86, a mocked SM89, alternate QK tiles, whole-row, split and CSR-only routes, and explicit overrides. The mixed online branch and fallback paths passed the FP64 output checks, exact same-warp CTA placement comparisons and changed-input Graph replay checks on RTX 3080.

| Matrix and schedule | Auto vs explicit 2, identity | Auto vs explicit 2, interleave |
|---|---:|---:|
| bcsstk17, online mixed | 57.36% | 57.39% |
| wiki-Vote, online mixed | 44.08% | 50.84% |
| p2p-Gnutella31, online CSR-only | −0.03% | 0.32% |

The table reports paired CUDA Graph latency reductions in two independent processes. The workload used compact BF16 Q/K, QK width 33, and value width 67. The auto option was run in the same shuffled timing rounds as explicit two and four. CSR-only ignores the requested interleave placement. Pairs with the same selected warp count can differ due to timing variation.

On bcsstk17, Nsight confirmed that the auto warp option launched 64 threads with the whole-row schedule and 128 with the online schedule. These captures verify dispatch and use different schedules. The paired timing table above holds the schedule fixed. The benchmark times CUDA Graph replay and does not characterize the option's eager Python overhead.

GPU work used the shared RTX 3080 lock with exclusive use confirmed by the operator. Windows telemetry was not continuously recorded.

[Paired timings 1](repeat-1.csv) · [Paired timings 2](repeat-2.csv) · [Summary](auto-effect.csv) · [Nsight](nsys-launch.csv) · [Dispatch checks](dispatch-check.log)

For reproduction, use the [holdout benchmark](../warp-holdout/README.md) with `--paired-warps --warps 2 4 auto --modes identity interleave-256 --widths 33 --value-widths 67 --seeds 149 --schedules auto online`. Pass bcsstk17, p2p-Gnutella31 and wiki-Vote as the matrices, use compact Q/K, and run twice with different output filenames.
