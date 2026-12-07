# Warp-count holdout by CSR attention launch path

[한국어](README.ko.md)

RTX 3080 validation of the previous [value-width-32 warp comparison](../paired-warps/README.md) at QK width 33. We compared 2 and 4 warps at value width 64 with pitched BF16 Q/K and at value width 67 with compact BF16 Q/K. The two layout settings change value width and Q/K pitch together. Each measured setting used two seeds, two independent processes, the auto and explicit online remainder requests, and three CTA placements. The window and short-row QK tiles were configured to 32. The benchmark checked an FP64 reference and bitwise agreement with the same-warp identity placement before and after Graph replay on modified inputs.

The CPU launch plan identifies the actual route for each setting. CSR-only means the plan extracted no Tensor Core window. Split means the plan extracted windows but the call did not use the mixed launch. Both routes can reuse the same execution for all three requested placements, so the table only counts identity rows.

| Actual route | Pairs | 4-warp wins | Median reduction versus 2 warps |
|---|---:|---:|---:|
| Mixed single grid | 56 | 56 | 34.33% |
| Split remainder and windows | 8 | 3 | −0.32% |
| CSR-only remainder | 48 | 25 | 2.25% |

Across all three placements the mixed grid improved in 168 of 168 comparisons. The 4-warp CSR-only identity path regressed 37.32% at the median on compact p2p-Gnutella31 with auto scheduling. This bounds the case for extending the 4-warp policy beyond the mixed grid. An offline rule that selects four warps for the actual mixed online route selected 48 identity pairs and improved every one, with a 34.33% median reduction and an 11.37% minimum reduction. This rule adds evidence for a planner experiment on SM86. Validation on held-out graphs and other hardware remains necessary before making it a default.

Nsight recorded the wiki-Vote compact online identity kernel at 272.163→150.773 µs (44.60% lower) from 2→4 warps. The launch kept 2,142 CTAs, 255 registers per thread, and 40 KiB dynamic shared memory per CTA. The CTA size changed from 64 to 128 threads. Register count alone does not explain this improvement.

The shared RTX 3080 lock covered all GPU work with operator confirmation of exclusive use. No compute process was visible to WSL before any measurement phase. Windows telemetry was not sampled continuously.

[Launch plans](launch-plan.csv) · [Paired effects](warp-effect.csv) · [Nsight](nsys-launch.csv)

To reproduce, use the benchmark and shared-lock procedure from the [previous experiment](../paired-warps/README.md). Use `--widths 33 --seeds 149 211 --schedules auto online --modes identity after-windows-256 interleave-256`. Run each matrix and layout twice. For pitched runs use `--value-widths 64 --pitched`. For compact runs use `--value-widths 67`. Use the seven matrices in the launch plan and no synthetic fixtures. For the two profiles use only wiki-Vote, compact value width 67, width 33, seed 149 and online scheduling. Pass either `--warps 2` or `--warps 4` and `--profile identity` in place of paired timing options.
