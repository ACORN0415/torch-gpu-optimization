# Reusable packed uploads for CPU CSR attention plans

[한국어](README.ko.md)

`AttentionWindowPlan.prepare_upload()` creates an aligned CPU snapshot for repeated CUDA uploads. It supports optional pinned host memory. The snapshot does not keep the original plan alive. Each `snapshot.to("cuda", non_blocking=True)` creates an independent device allocation. Consume it on the same stream or establish stream ordering before consumption elsewhere. Treat the snapshot's backing storage as immutable. The existing one-shot packed transfer uses the same layout.

The benchmark times each upload through a device synchronization, with preparation reported separately. It compares separate tensor transfers, repacking for every upload, and prepared pageable and pinned snapshots. Each of three independent processes used nine shuffled rounds of 16 uploads per method. The benchmark warms the allocator, so one-time preparation results do not model the first pinned allocation in a cold process.

| Matrix | Separate | Repack every upload | Prepared pageable | Prepared pinned |
|---|---:|---:|---:|---:|
| email-Eu-core | 166.49 µs | 152.65 µs | 76.24 µs | 68.78 µs |
| bcsstk17 | 230.13 µs | 220.61 µs | 125.29 µs | 96.14 µs |
| cage12 | 1,085.66 µs | 1,996.81 µs | 940.13 µs | 766.35 µs |

The pinned snapshot lowered per-upload wall time by 54.38–61.59% versus packing on each upload. Its one-time preparation medians were 61.02, 72.08 and 557.65 µs, respectively. On cage12, the pinned snapshot plus its first upload cost more than a separate upload at median; two uploads amortized preparation when comparing these two median estimates. The pinned snapshot retains CPU memory for the packed payload while it lives.

Nsight captured 12 copies per method for bcsstk17. Total H2D copy time was 0.616 ms for repacking and 0.614 ms for the pinned snapshot. The measured wall time reduction includes avoiding CPU staging and submission work. It is not proportional to the change in profiled copy time.

CPU checks verified aligned int16 and int32 layouts, isolation from source mutation, and source storage release. GPU checks compared all index tensors, bitwise attention output, a separate stream upload, and CUDA Graph replay on updated inputs. The GPU runs used the shared lock. Windows telemetry was not sampled continuously.

[Paired summary](summary.csv) · [One-shot Nsight](bcsstk17-repack-memory.csv) · [Pinned Nsight](bcsstk17-pinned-memory.csv)

Run [bench.py](bench.py) with each matrix, `--phase 1` through `--phase 3`, and distinct `--out` paths. Use `--profile repack` or `--profile pinned` instead of `--out` for the Nsight capture. Hold the shared RTX 3080 lock throughout.
