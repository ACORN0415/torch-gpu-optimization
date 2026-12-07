# Direct caller output in the two-pass CSR attention fallback

[한국어](README.ko.md)

The two-pass CSR attention fallback computes CSR probabilities and multiplies them by V. With a supplied output buffer, the final CSR SpMM now writes directly into it. The caller's buffer must be contiguous, match the requested FP32 or BF16 output and shape, and share no storage with inputs or CSR plans. Probability intermediates remain in the two-pass path.

We compared direct output against allocating the SpMM output and copying it into the same preallocated caller buffer. The workload used QK width 79, value width 67, BF16 inputs, and a whole-row tile footprint that forces the fallback. All measurements used the same output dtype within each pair. Each independent seed used 11 shuffled CUDA Graph timing rounds. Timings are per attention call.

| Matrix | Output | Graph latency reduction | Peak extra allocation, copy → direct | Graph reservation, copy → direct |
|---|---|---:|---:|---:|
| wiki-Vote | FP32 | 2.58% | 2,639,360 → 830,464 B | 22 → 2 MiB |
| wiki-Vote | BF16 | 2.10% | 1,527,296 → 830,464 B | 22 → 2 MiB |
| ca-AstroPh | FP32 | 11.84% | 37,729,280 → 4,020,224 B | 56 → 20 MiB |
| ca-AstroPh | BF16 | 6.07% | 19,869,696 → 4,020,224 B | 38 → 20 MiB |

Memory columns are median allocator deltas and exclude the caller output allocated before measurement. Nsight showed the same three kernels per attention call for both paths. The wiki-Vote copy capture reported device-to-device memcpy activity and the direct path reported none.

The attention check covered mixed and fallback dispatch, empty rows, updated inputs after Graph capture, and FP32 and BF16 outputs. The dedicated benchmark checked bitwise equality against the copy path, row-subset initialization, fused empty rows, and an atomic segment's zero initialization. It also checked rejection of an input-aliasing output. All GPU work held the shared RTX 3080 lock. Windows telemetry was not sampled continuously.

[Timing and allocation](summary.csv) · [Nsight](nsys-summary.csv) · [Correctness log](correctness.log)

Run [bench.py](bench.py) with wiki-Vote and ca-AstroPh separately in phases selected by `--seed 1`, `--seed 2`, and `--seed 3`. Use `--profile copy` or `--profile direct` to reproduce the 128-call Nsight captures instead of timing.
