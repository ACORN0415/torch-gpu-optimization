# Packed uploads and GPU plan residency

[한국어](README.ko.md)

On RTX 3080 we compared CPU cache hits with separate tensor uploads, the same cache with one packed upload, and repeated eager execution with a GPU-resident plan. Packed CSR baselines used both whole and online schedules and were also measured with resident metadata. Inputs were compact BF16 Q/K of width 33 and value width 67. The hybrid online path used short-row and window QK tiles of 32 and automatic warp selection. All outputs matched the packed reference within FP32 tolerance.

Three independent processes measured batches of 1, 16, 64, 256 and 1,024 calls. The one-time resident preparation is recorded separately, including CPU lookup or construction and synchronized GPU upload. First-batch comparisons charge this preparation to both resident paths. Steady comparisons exclude it from both. Every reduction is paired with the faster of the corresponding two CSR baselines in the same replicate before taking the median.

| Matrix | Resident hybrid allocation | Steady reduction at 64 calls | First-batch reduction at 64 calls |
|---|---:|---:|---:|
| email-Eu-core | 110,592 B | 0.32% | −19.18% |
| bcsstk17 | 650,240 B | 64.62% | 46.64% |
| cage12 | 9,249,280 B | −12.21% | −34.97% |

At 1,024 calls, bcsstk17 resident hybrid had 68.01% lower latency in steady state and 66.69% lower latency with preparation included. Its resident CSR metadata used 1,802,752 bytes versus 650,240 bytes for the packed hybrid plan. These are allocator deltas for retained metadata and exclude input and output buffers.

Nsight measured 72 host-to-device calls for 12 separate-upload preparations and 12 calls with packing. GPU copy time changed from 0.689 to 0.618 ms over the entire capture. At a 64-call batch, cached hybrid setup on bcsstk17 went from 3.57 to 3.19 ms with packing. On cage12 it went from 18.81 to 20.09 ms. CPU staging and upload costs belong in the selector alongside the kernel time and retained bytes.

The entire run used the shared RTX 3080 lock with operator confirmation of exclusive use. Windows telemetry was not collected continuously. Neither resident reuse nor packed uploads are enabled automatically by this benchmark.

[Paired summary](summary.csv) · [Separate uploads](bcsstk17-prep-cached-memory.csv) · [Packed uploads](bcsstk17-prep-cached-packed-memory.csv)

Use [bench.py](../bench.py) with `--compare-plan-residency --calls 1 16 64 256 1024` in phases 1–3 for each mask. Reuse one CPU cache directory and hold the shared lock. For preparation profiles, use `--compare-auto-warps` with either `--profile-preparation cached` or `--profile-preparation cached-packed`.
