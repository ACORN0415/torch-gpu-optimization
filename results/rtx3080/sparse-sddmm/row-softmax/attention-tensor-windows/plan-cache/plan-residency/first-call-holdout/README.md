# Held-out comparison of first-call and amortized latency models

[한국어](README.ko.md)

The calibrated linear selector uses preparation plus expected calls times the amortized per-call latency. We tested replacing the first call's estimate with the median one-call batch timing, retaining the linear model for subsequent calls. Both variants calibrate only on phases 1–3 of the [residency experiment](../README.md). Phase 5 repeats the same three matrices in separate RTX 3080 processes and is independent of the previous phase-4 evaluation.

Across 45 paired decisions, the first-call model changed one selection. For cage12 at one call and a 512 KiB persistent budget it switched from packed online CSR to packed CSR, raising loss against the fastest feasible measurement from 0% to 16.41%. First-batch loss medians were 0% across all 15 call-count/matrix conditions for either model, and 16.13% across the three single-call conditions. The worst first-batch loss was 110.82% for email-Eu-core at one call under either model. The observed resident CSR preparation alone cost about 1.14 ms in that replicate. The faster nonresident CSR path finished in 0.68 ms. A separate first-call term does not address that preparation variability.

The experimental model is available in the evaluator. The production cost selector retains its original linear API. The phase-4 reports were reproduced byte for byte with default evaluator options. These are repeat-level holdouts on the same graphs and hardware, with single measurements as the fastest-feasible reference. The GPU run held the shared RTX 3080 lock and passed the packed-reference checks. Windows was not monitored continuously.

[Linear model results](linear.csv) · [First-call model results](first-call.csv)

To reproduce, run the [residency benchmark](../../bench.py) with phase 5. Invoke [the evaluator](../evaluate_planner.py) with `--heldout-phase 5` and use `--first-call-model` for the experimental variant.
