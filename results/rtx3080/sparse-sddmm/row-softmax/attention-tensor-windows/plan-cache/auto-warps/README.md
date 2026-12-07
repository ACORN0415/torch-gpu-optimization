# Eager reuse costs with automatic warp selection

[한국어](README.ko.md)

The RTX 3080 measurement compares packed CSR (whole and online) against fresh and disk-cache-hit hybrid plans at compact BF16 Q/K width 33 and value width 67. Hybrid uses the online remainder, window and short-row QK tiles 32, and identity CTA placement. The selector uses its previously validated SM86 rule. Hybrid results matched packed attention within FP32 tolerance before timing.

The timer includes CPU preparation or cache lookup, a synchronized GPU upload, and a synchronized eager batch. Each batch starts with a fresh GPU plan; even cache hits transfer the CPU plan to the GPU. Measurements are medians over three independent processes with rotated method order. Triton compilation, first cache population, and input creation are outside the timed batch. The raw environment records the cache miss separately. The comparison uses the faster CSR baseline for each matched replicate.

| Mask | Cached auto, 1 call | Cached auto, 64 calls | Cached auto, 1,024 calls |
|---|---:|---:|---:|
| email-Eu-core | 89.33% slower | 16.02% slower | 5.01% slower |
| bcsstk17 | 154.51% slower | 57.64% faster | 67.69% faster |
| cage12 | 282.56% slower | 25.14% slower | 11.77% slower |

On bcsstk17, the earliest tested batch with three wins out of three was 16 calls for cached auto and 256 calls for fresh auto. The crossings fall in (1, 16] and (64, 256] at the tested granularity. At 1,024 calls on bcsstk17, cached auto took 113.42 ms and cached fixed four took 113.89 ms; this measures combined eager execution and does not isolate Python selector overhead. The cache reduced median bcsstk17 setup at 64 calls from 23.41 to 3.02 ms. Nsight measured 72 host-to-device transfers and roughly 0.69 ms of total copy time in both fresh and cached 12-preparation profiles. The setup benefit was therefore outside the measured GPU copies.

The two CSR baselines, reuse counts, and plan state matter to a route selector. A disk-cache hit and a resident GPU plan have distinct costs. The results do not measure persistent GPU-plan reuse or another GPU. Whole-run RTX 3080 locking and pre-stage CUDA process checks were used, with operator confirmation of exclusive GPU use. Windows was not monitored continuously.

[Paired summary](summary.csv) · [Fresh upload profile](bcsstk17-prep-fresh-memory.csv) · [Cached upload profile](bcsstk17-prep-cached-memory.csv)

Use the [plan-cache benchmark](../bench.py) with `--compare-auto-warps --calls 1 16 64 256 1024`, separate output directories, and phases 1–3 for each mask. Reuse one application-owned cache directory. Hold the shared GPU lock across runs. Use `--profile-preparation fresh` and `--profile-preparation cached` for the Nsight preparation profiles.
