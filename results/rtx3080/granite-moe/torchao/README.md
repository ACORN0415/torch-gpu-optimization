# RTX 3080 MoE weight quantization and torchao

The layer comparison uses the same expert weights from layers 0 and 12 of the pinned Granite checkpoint, synthetic BF16 activations, top-8, and fixed balanced and skewed routes at 1, 16, 128, and 512 tokens. At one token the two routing labels use the same assignment IDs. All methods reuse precomputed routes. Timing includes gather, gate/up, SwiGLU, down, and ordered combine. The torchao path invokes one Linear per active expert for each projection and uses the same PyTorch combine as the per-expert BF16 control. It measures this torchao integration rather than a native grouped torchao operator. The compiled comparison compiles each expert's projection pair with `torch.compile` and excludes compilation time.

| Layer weight format | Weight allocation represented by tensors | Relative L2 error vs. grouped BF16 across tested routes |
|---|---:|---:|
| BF16 | 96.00 MiB | Reference |
| Project INT8 | 48.25 MiB | 1.34–1.53% |
| torchao INT8 per-row | 48.31 MiB | 1.39–1.57% |
| Project INT4 group 64 | 27.00 MiB | 16.60–18.57% |
| torchao INT4 group 64, tile-packed | 36.00 MiB | 13.00–15.29% |

The project and torchao formats differ in packing and quantization parameters. This table compares complete formats using the same source weights. Per-expert torchao INT4 uses BF16 on this GPU. The following ranges span the two layers under balanced routing and use CUDA Graph replay.

| Path | 1 token (µs) | 128 tokens (µs) |
|---|---:|---:|
| Project grouped INT8 | 75.9–76.3 | 202.4–202.6 |
| Project grouped INT4 | 187.9–188.9 | 323.3–325.5 |
| torchao INT8, compiled per expert | 75.4 | 8,448.5–8,679.6 |
| torchao INT4, compiled per expert | 62.6–63.5 | 516.6–539.3 |

Compiled torchao INT4 won the single-token graph comparison against the project INT4 kernel. At 128 tokens, grouped execution was faster. Eager wall times and peak additional allocations are in each CSV. The observed compiled torchao INT8 slowdown at 128 tokens reproduced in both layers of this particular integration.

## Full Granite evaluation

The full-model experiment compares the project paths under FP16 activations on identical 8,192 WikiText tokens. Torchao measurements above cover individual expert layers. Each latency value is the median of five warm measurements on a shared RTX 3080 in one process per mode.

| Mode | Resident GPU allocation | 512-token prefill | 12-token greedy generation including prefill | WikiText perplexity | Argmax matches vs. FP16 |
|---|---:|---:|---:|---:|---:|
| Ordered FP16 | 2,545.67 MiB | 43.50 ms | 425.28 ms | 20.1562 | 8,192 |
| W8A16 | 1,399.67 MiB | 43.26 ms | 437.10 ms | 20.1808 | 7,965 |
| W4A16 group 64 | 889.67 MiB | 65.60 ms | 449.99 ms | 22.1383 | 6,692 |
| W4A16 group 32 | 961.67 MiB | 63.12 ms | 463.53 ms | 21.8887 | 6,829 |

W8A16 retained the best memory and quality tradeoff in this run. Smaller INT4 groups recovered some quality at a 72 MiB resident cost over group 64. INT4 remains an explicit memory-saving option. Packed INT4 and INT8 reference tests passed, including changed routes under CUDA Graph replay.

## Reproduce

Use the [pinned Granite and WikiText setup](../../../../README.md#real-granite-moe-checkpoint-validation) with PyTorch 2.14.1+cu126 and torchao 0.18.0 in an isolated dependency path. Run `python -m torch_gpu_optimization.moe.benchmarks.moe_torchao_bench --model <model-dir> --corpus <parquet> --out <directory>`. Add `--layer 12 --phase 1` for the second layer, or `--compile-experts --tokens 1 128` for the compiled comparison. For the full model, use `python -m torch_gpu_optimization.granite.benchmarks.granite_model_bench --mode int4 --int4-group 32 --eval-chunks 64 --repeats 5` with the same model, corpus, and a JSON output path.

[torchao workflow](https://docs.pytorch.org/ao/stable/workflows/inference.html) · [Compiled layer 0 data](compiled/latency.csv) · [Compiled layer 12 data](compiled-layer-12/latency.csv) · [Full INT4 group 32](granite-int4-g32.json)
