# Granite model with INT8 attention projections on RTX 3080

Rowwise INT8 and SmoothQuant each replace the query and attention output projections in every layer, for 48 projections in total. The rest of the model runs in BF16. SmoothQuant uses two 512-token calibration windows from the original BF16 graph. Three nonoverlapping evaluation windows from WikiText are held out. [Granite checkpoint](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-instruct/tree/ffec3c35bdfd97a06f0b4cd5fcc92cd9b1584445) · [WikiText revision](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3)

| Model | Perplexity | Next-token argmax vs BF16 | Greedy prefix matches per prompt |
|---|---:|---:|---|
| BF16 | 12.8120 | 6144 / 6144 | 32, 32, 32 |
| Rowwise INT8 | 12.8788 | 5909 / 6144 | 13, 6, 32 |
| SmoothQuant INT8 | 12.8471 | 5935 / 6144 | 13, 13, 32 |

Perplexity pools equal-length windows in log space over twelve independent 512-token contexts. Greedy evaluation uses three 128-token prompts and 32 generated tokens per prompt with KV caching. It reports matching prefixes and does not time generation.

Nsight Systems captures five independent 512-token no-cache forwards. SmoothQuant had 240 quantization and 240 INT8 linear kernel invocations, corresponding to 48 of each per forward. Aggregate CUDA kernel duration was 28.44 ms per BF16 forward and 28.96 ms per SmoothQuant forward in the trace. This is the sum of GPU kernel durations and excludes CPU gaps.

The no-cache prefill timings use independent processes in BF16 → rowwise → SmoothQuant and then reverse order. Each process evaluates identical 16-, 128- and 512-token prefixes and produces only the final-step logits. The benchmark discards each output before measuring another length. CUDA allocator measures include model weights, input IDs and other live CUDA tensors and exclude reserved and off-allocator memory. Timing excludes checkpoint loading, calibration and weight preparation.

Pooled medians over 54 timed samples per mode and length. Memory columns are medians over six observations per mode.

| Model | 16 tokens ms | 128 tokens ms | 512 tokens ms | Resident MiB | 512-token peak MiB |
|---|---:|---:|---:|---:|---:|
| BF16 | 63.35 | 65.10 | 63.88 | 2556.43 | 2592.78 |
| Rowwise INT8 | 69.17 | 70.51 | 70.40 | 2508.81 | 2545.16 |
| SmoothQuant INT8 | 69.82 | 72.12 | 70.70 | 2509.00 | 2545.34 |

[Matched comparison with fused QKV and cached decode parity](qkv-fusion/)
