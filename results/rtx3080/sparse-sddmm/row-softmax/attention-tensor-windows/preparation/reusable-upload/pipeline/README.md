# Overlap pinned plan uploads with CSR attention

[한국어](README.ko.md)

`snapshot.to("cuda", non_blocking=True, out=buffer)` uploads into a contiguous, 128-byte-aligned CUDA byte buffer of the packed snapshot's size. The returned plan aliases the buffer. The caller orders the copy before consumers and waits for consumers before overwriting the buffer. Without `out`, the call still allocates an independent GPU copy.

The RTX 3080 benchmark alternates two different CSR masks and reuses the same two GPU buffers in both methods. The serial path puts both uploads and attention on one stream. The overlap path uses a dedicated copy stream and per-buffer ready and consumed events. Timing includes enqueue and synchronization, and excludes allocating the two reusable GPU buffers and preparing their pinned host snapshots.

| Alternating pair | 2 calls | 16 calls | 64 calls | H2D overlap in 64-call trace |
|---|---:|---:|---:|---:|
| bcsstk16 / bcsstk18 | 1.03% | 2.95% | 3.37% | 44.84% |
| cage12 / bcsstk17 | 2.42% | 7.00% | 7.75% | 10.33% |

Latency reductions are medians of three independent paired runs. Each run used nine shuffled rounds per call count. Nsight measured 0% copy/compute overlap in both serial captures. Each capture had 64 copies and 64 kernels. Set-up storage was 1,319,296 and 9,898,752 bytes, respectively. Within each pair, the maximum extra GPU allocation beyond the pre-existing buffers matched for both methods.

Correctness checks queued alternate copies and kernels without synchronizing each call, then compared all outputs bit for bit with independent-plan results before and after changing Q. They also rejected wrong-sized and misaligned output buffers. All GPU work ran under the shared lock. Windows telemetry was not captured continuously.

[Paired timing summary](summary.csv) · [Nsight overlap](nsys-overlap.csv) · [Correctness checks](check.log)

Run [bench.py](bench.py) three times per pair with phases 1–3 and distinct output names. For the Nsight captures use `--profile serial` or `--profile overlap` instead of `--out`. Export each capture to SQLite and pass it to [summarize_trace.py](summarize_trace.py). The structural matrix fixtures and checksums are in the [graph holdout report](../../../plan-cache/plan-residency/graph-holdout/README.md).
