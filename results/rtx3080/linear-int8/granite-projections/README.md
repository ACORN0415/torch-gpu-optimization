# Granite attention projection replay on RTX 3080

This experiment records BF16 inputs and weights from `q_proj` and `o_proj` in Granite layers 0, 12 and 23. All six projections have N=K=1024. Hooks observe the inputs from the unchanged BF16 model. Each projection runs independently with the same recorded inputs under all methods. The experiment measures local projection error and latency. Full-model generation quality, throughput and VRAM are outside this replay. [Pinned Granite checkpoint](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct/tree/ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445)

SmoothQuant calibration uses two disjoint 512-token windows starting at 0 and 4096. Held-out evaluation uses the 512-token windows starting at 16384, 32768 and 49152, and their 16-token prefixes. The CSV includes model, tokenizer and corpus hashes. [Pinned WikiText revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3)

| Method | 16-row median relative L2 | 512-row median relative L2 | 16-row Graph µs | 512-row Graph µs | 512-row eager µs |
|---|---:|---:|---:|---:|---:|
| BF16 | — | — | 13.95 | 28.59 | 35.31 |
| Rowwise INT8 | 2.04% | 1.83% | 13.95 | 20.05 | 113.42 |
| Activation group 128 | 1.20% | 1.17% | 13.48 | 25.47 | 123.31 |
| Activation and weight group 128 | 1.05% | 1.02% | 12.89 | 24.75 | 122.22 |
| Both grouped, packed scales | 1.05% | 1.02% | 13.06 | 28.54 | 123.55 |
| SmoothQuant INT8 | 1.05% | 0.99% | 14.12 | 20.60 | 111.80 |

Relative L2 uses the BF16 projection as reference and aggregates 18 projection/window pairs at each row count. Timing columns are pooled medians over 108 samples per method at each size and clock, collected over six projections and three fresh processes. Each process times a different held-out window and rotates every position in the method order. INT8 timings include online activation quantization and exclude weight preparation. Both grouped layouts returned identical values for all held-out inputs.

At 512 rows, the per-call eager PyTorch allocator peak above the pre-call allocation was 1 MiB for BF16, 1.502 MiB for rowwise INT8 and SmoothQuant, and 1.516 MiB for the group variants. Static weights and CUDA Graph pools are outside those peaks. Each BF16 weight matrix occupies 2 MiB. INT8 weights occupy 1 MiB plus scale storage. Grouped weights use 32 KiB of scales per projection; rowwise weights use 4 KiB. SmoothQuant uses one additional 4 KiB vector per projection.

Reproduce with the dependencies used in `environment.json`, `granite_prepare.py` and `granite_dense_int8_bench.py`. Use phases 0, 1 and 2 for timings on the three evaluation windows. The Nsight capture uses only the first held-out window of layer 0 `q_proj` at 512 rows.

Nsight Systems recorded one CUDA kernel per BF16 call and two for both sampled INT8 paths. The standalone BF16 profile had higher GPU duration than the interleaved latency trials, so its duration is kept as a separate observation. The reported performance comparison uses the interleaved timings.
