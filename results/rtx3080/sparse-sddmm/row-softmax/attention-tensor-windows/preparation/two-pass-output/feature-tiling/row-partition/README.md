# Row-partitioned CSR softmax and segmented sampled dots

[한국어](README.ko.md)

The RTX 3080 comparison reuses one probability buffer and the same final CSR SpMM. The baseline computes sampled QK dots one CTA per row and normalizes in place. Segmented mode computes all sampled dots in 16-edge CTA segments, then normalizes one row per CTA. Partitioned mode fuses QK and softmax for rows of degree at most 128 or 256 and segments only the remaining rows. The short and long paths write disjoint portions of the same buffer.

The test matches the previous feature-tiling conditions. QK width is 79, V width is 67, and inputs are BF16. All cases passed the sampled FP64 probability and output references, including the longest rows, and Graph replay with changed Q and V. The table shows median paired Graph latency reductions across three seeds, with 11 shuffled timing rounds per seed.

| Mask | Segment all | Fuse through degree 128 | Fuse through degree 256 |
|---|---:|---:|---:|
| wiki-Vote | 6.58% | −5.54% | −43.41% |
| ca-AstroPh | 8.94% | −16.98% | −38.78% |

On wiki-Vote, Nsight measured the sampled-dot median at 150.31 µs for the baseline and 135.33 µs for full segmentation. Splitting at 128 gave the long sampled-dot path a 30.82 µs median and spent 153.14 µs in the fused short-row kernel. The partial fusion did not win despite shrinking the separate sampled-dot work.

Full segmentation retained 87,760 B of extra metadata on wiki-Vote and 286,960 B on ca-AstroPh. The peak additional allocation during a launch, after plan preparation, was unchanged. Preparation starts with a Python-built segment list for the entire mask, then filters it and uploads the candidate. Median setup was 7.12 ms and 110.48 ms for full segmentation on the two masks. This is an optimization candidate for reused masks. The prototype does not change production scheduling.

All GPU work held the shared RTX 3080 lock. Windows telemetry was not continuously sampled.

[Matched timings](summary.csv) · [Nsight kernels](nsys-kernels.csv)

Run the [parent benchmark](../bench.py) with `--partition-rows` and seeds 1–3 on both masks. Profile `separate`, `segmented`, `split128`, or `split256` under the shared lock.
