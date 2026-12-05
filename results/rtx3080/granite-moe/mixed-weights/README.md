# RTX 3080 Granite mixed INT8/INT4 expert projections

Granite has a larger gate/up projection than down. We packed one of those projections as signed groupwise INT4 and kept the other per-output INT8, using FP16 activations in all runs. We compared both placements and INT4 group sizes 32 and 64 on a shared RTX 3080, with five warm timings per case. The pinned model and WikiText bytes match across modes. Quality was measured on two nonoverlapping 8,192-target samples. Latency used the same prompts in both sweeps.

| Case | Resident MiB, initial | 512-token prefill, initial / held-out run (ms) | Initial PPL | Held-out PPL |
|---|---:|---:|---:|---:|
| Ordered FP16 | 2,545.67 | 43.59 / 44.46 | 20.1562 | 17.4768 |
| All INT8 | 1,399.67 | 44.08 / 43.22 | 20.1808 | 17.5498 |
| Gate/up INT4 group 64, down INT8 | 1,060.67 | 54.70 / 56.89 | 20.9909 | 18.4153 |
| Gate/up INT4 group 32, down INT8 | 1,108.67 | 53.99 / 56.33 | 21.0298 | 18.1530 |
| Gate/up INT8, down INT4 group 32 | 1,252.67 | 45.93 / 51.46 | 20.9273 | 18.5394 |
| All INT4 group 64 | 889.67 | 65.66 / — | 22.1383 | — |

The gate/up group-64 configuration saves 339 MiB, or 24.2%, relative to all INT8. It improves the initial full-INT4 perplexity and prefill while taking more memory. Its prefill latency was 24–32% higher than all INT8 across the two runs. Group 32 recovers quality in the held-out sample at a 48 MiB resident cost, while the initial ranking reverses. The single 12-token greedy prompt matched all 12 FP16 choices with gate/up group 64 and all INT8. That prompt was reused across both runs.

The mixed path is explicit through `moe_forward`'s `int4_group` for gate/up and `down_int4_group` for down. Set either group to zero for INT8 and pass the corresponding per-output scales. Omitting the down override keeps the shared-group behavior. The references cover FP16/BF16, odd K, both projection orders, different INT4 group sizes, ordered/chunked/atomic combine and changed-route graph replay. These measurements keep all INT8 as the general comparison point and characterize mixed weights as a capacity option.

Use the [pinned setup](../../../../README.md#real-granite-moe-checkpoint-validation) and run `python -m torch_gpu_optimization.granite.benchmarks.granite_model_bench --mode int4-up --int4-group 64 --eval-chunks 64 --repeats 5` with a model, corpus, and output path. Add `--eval-offset 8192` for the second quality sample; use `int4-down` to change the other projection. The report JSON files hold timing samples and provenance, and `argmax.csv` holds the per-token predictions.

[Initial summary](initial/summary.csv) · [Held-out summary](held-out/summary.csv) · [Correctness](correctness.log)

[Gate/up tile tuning](prefill-tiles/README.md) and [layer-selective INT4](layer-masks/README.md) measure two ways to refine the mixed format.

[Layer sensitivity and longer greedy generation](layer-sensitivity/README.md) confirmed that a 12-layer mask saves 169.50 MiB, while both tested masks diverged from INT8 on all six 64-token greedy continuations.

[INT4 scale search](scale-search/README.md) reduced checkpoint weight reconstruction error without changing the runtime packing. Neither unweighted nor activation-weighted scale fitting consistently improved model quality, so the default remains absmax.

[INT4 group scaling after dot](post-dot-scale/README.md) reduced latency for a matched large K tile, but did not improve consistently over the existing tuned or default prefill path.
