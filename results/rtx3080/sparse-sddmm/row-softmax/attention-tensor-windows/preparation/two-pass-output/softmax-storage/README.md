# In-place normalization of private CSR attention scores

[한국어](README.ko.md)

When sampled-dot softmax needs separate dot and normalization launches, the normalization now overwrites the private FP32 score vector. Each CTA loads, reduces and replaces its own disjoint CSR row. The standalone `csr_row_softmax` API still preserves caller-provided logits. The resulting probability vector remains available for the final SpMM.

The RTX 3080 experiment fixes a preallocated caller output and compares separate score/probability vectors with reusing score storage. Both paths use width-79 BF16 Q/K, width-67 BF16 V, and the same two-pass CSR algorithm. The benchmark compared probabilities and final output bit for bit and verified CUDA Graph replay after changing Q.

| Matrix | Output | Peak extra allocation | Median paired Graph latency reduction |
|---|---|---:|---:|
| wiki-Vote | FP32 | 830,464 → 415,232 B | 0.44% |
| wiki-Vote | BF16 | 830,464 → 415,232 B | 0.07% |
| ca-AstroPh | FP32 | 4,020,224 → 2,010,112 B | 0.70% |
| ca-AstroPh | BF16 | 4,020,224 → 2,010,112 B | 0.63% |

Allocation deltas exclude the preallocated output. The reserved Graph pool stayed at 2 MiB for wiki-Vote and 20 MiB for ca-AstroPh, so the live-allocation reduction did not translate into a smaller allocator reservation in these captures. Nsight for wiki-Vote measured the same three kernels and softmax kernel median of 22.305→22.306 µs. The primary measured gain was removing one edge-sized FP32 allocation.

Every GPU run held the shared RTX 3080 lock. Windows telemetry was not continuously recorded.

[Paired summary](summary.csv) · [Nsight kernels](nsys-kernels.csv) · [Correctness log](correctness.log)

Use [bench.py](../bench.py) with `--compare-softmax-storage`, each matrix separately, and seeds 1–3. Use `--profile separate` and `--profile inplace` for the Nsight captures.
