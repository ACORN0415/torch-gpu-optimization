# Caller-owned output buffers for attention CUDA Graphs

[한국어](README.ko.md)

Hybrid and packed CSR attention accept an optional contiguous CUDA `out` tensor matching the output shape and dtype. It must not alias the inputs or the plan. Mixed, online, and standard packed paths write directly into the supplied buffer. The two-pass fallback still allocates an intermediate result before copying into the output.

The RTX 3080 comparison used the same two input masks, pinned snapshots and upload buffers per pair, with overlap captured in a CUDA Graph. The caller-owned path allocates one output per mask before capture and reuses those outputs throughout replay. Both paths restore cleared upload buffers and write the correct output after changing Q. The separate attention test passed six output-buffer cases covering mixed, CSR-only, and two-pass dispatch with FP32 and BF16 outputs. It also rejected aliased and noncontiguous outputs.

| 64-call pair | Reserved by allocating Graph | Additional reservation for supplied outputs + Graph | Output payload | Median paired replay reduction |
|---|---:|---:|---:|---:|
| bcsstk16 / bcsstk18 | 20 MiB | 0 MiB + 0 MiB | 4,510,976 B | 2.10% |
| cage12 / bcsstk17 | 88 MiB | 34 MiB + 0 MiB | 37,842,136 B | −0.10% |

Reservation is the incremental increase reported by the CUDA caching allocator. It can be smaller than the live payload when allocations fit in previously reserved segments. The first pair's zero increment therefore still includes live output storage. The reported timing effect is the median of three phase-level paired reductions, so it can differ from the ratio of the separate latency medians.

In the 64-call trace, each variant performed 64 H2D transfers and 64 attention kernels. The proportion of H2D overlapping compute changed from 82.53% to 81.16% on the structural pair and from 9.80% to 8.37% on the uneven pair. The primary measured benefit was reduced incremental GPU reservation. GPU work was serialized with the shared RTX 3080 lock. Windows telemetry was not collected continuously.

[Timing and reservation](summary.csv) · [Nsight](nsys-overlap.csv) · [Correctness](output-check.log)

Use [bench.py](../bench.py) with `--compare-graph-outputs` and phases 1–3. Profile with `--profile graph-overlap` and `--profile graph-overlap-out` separately.
