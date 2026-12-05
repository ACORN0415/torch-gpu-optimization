# RTX 3080 layer-selective INT4 gate/up

The same Granite checkpoint, group-64 weights, FP16 activations, and 16,384 WikiText targets were used throughout. Down stays INT8. Each partial configuration selects 12 of 24 layers, so all three have the same resident allocation. Five warm timings per mode were taken on a shared GPU.

| INT4 gate/up layers | Resident MiB | 512-token prefill ms | Perplexity |
|---|---:|---:|---:|
| None (all INT8) | 1,399.73 | 37.78 | 18.8194 |
| All | 1,060.73 | 42.03 | 19.6610 |
| 0–11 | 1,230.23 | 40.07 | 19.1482 |
| 12–23 | 1,230.23 | 42.28 | 19.3432 |
| Even indices (0, 2, …, 22) | 1,230.23 | 40.30 | 18.8979 |

Even-index selection saves 169.50 MiB relative to all INT8 and gives the smallest perplexity increase among the same-memory candidates on this sample. Use `python -m torch_gpu_optimization.granite.benchmarks.granite_model_bench --mode int4-up --int4-group 64 --int4-layers 0 2 4 6 8 10 12 14 16 18 20 22 --eval-chunks 128` with the pinned model and corpus.

[Per-token predictions](argmax.csv) · [Even-index run](alternate.json) · [All-INT8 control](int8.json)

## Held-out comparison

The next 8,192 WikiText targets (offset 16,384) yielded perplexities of 19.0805 for all INT8, 19.2051 for even-index INT4, and 19.4625 for odd-index INT4. All three produced the same 12 tokens on the separate greedy prompt. The even-index mask again uses 169.50 MiB less resident GPU allocation than INT8. With `--tune-int4-prefill`, its 512-token median went from 39.08 ms to 38.88 ms in one nine-sample comparison. Quality statistics and token predictions matched exactly. The flag exposes the tested gate/up tile only on the matching Granite shape and 512-token prefill. The small model-level timing difference does not establish a default improvement for a half-quantized model.

[Held-out predictions and all timing samples](held-out/)
