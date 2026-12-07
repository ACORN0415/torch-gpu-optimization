# CUDA Graph replay for overlapped attention plan uploads

[한국어](README.ko.md)

The benchmark captures the two-buffer upload and attention pipeline with pinned host sources and prebuilt device views. The overlap capture uses events to join the transfer and compute streams. Graph replay uses the same host and device addresses. Keep those buffers and input tensors alive until replay completes. The benchmark replays graphs serially because they share the same upload buffers.

The RTX 3080 comparison uses the same already-bound buffers in eager and captured execution. The numbers below compare the overlapped CUDA Graph against the overlapped eager path. Capture cost measures graph construction after warm-up, with normal allocator caching released before measuring incremental reservation. Timing excludes host snapshot preparation, device buffer allocation, and initial view binding.

| Alternating masks | 64-call eager | 64-call Graph | Median paired reduction | Median capture cost | Additional CUDA reservation | Median break-even replays |
|---|---:|---:|---:|---:|---:|---:|
| bcsstk16 / bcsstk18 | 11.44 ms | 9.20 ms | 20.09% | 10.14 ms | 20 MiB | 5 |
| cage12 / bcsstk17 | 94.35 ms | 94.23 ms | 0.26% | 11.53 ms | 88 MiB | 47 |

Break-even is the first integer replay count for which the cumulative paired savings exceed capture cost, calculated per replicate before taking the median. The uneven pair's per-batch effect is small, so its estimated break-even is sensitive to timing variation. Added reservation is the allocator's increase per graph capture. It is not the size of live plan data.

Nsight captured 64 uploads and 64 attention kernels per replay. Serial graphs overlapped no H2D intervals with the kernels. Overlapped graphs covered 86.26% of H2D time for bcsstk16/bcsstk18 and 9.72% for cage12/bcsstk17. Both cleared device plan buffers were restored on replay, and the last output for each mask matched independent-plan execution bit for bit before and after updating Q.

The GPU run held the shared RTX 3080 lock. Windows telemetry was not sampled continuously. The results cover fixed alternating masks and a fixed capture length.

[Matched timings](summary.csv) · [Nsight](nsys-overlap.csv) · [Replay validation](check.log)

Follow the [pipeline reproduction procedure](../README.md) with `--compare-graphs`. Use `--profile graph-serial` or `--profile graph-overlap` to trace one 64-call replay. Use `--check-only --compare-graphs` to repeat the buffer-clearing correctness checks.
