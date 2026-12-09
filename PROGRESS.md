# Development progress

[한국어](PROGRESS.ko.md)

The milestone measurements below used an RTX 3080. Follow-up runtime measurements on RTX 4090 cover selected histogram, grouped GEMM, MoE, linear, and sparse workloads. Each report states its device and timing scope. [RTX 4090 reports](results/rtx4090/README.md)

| Status | Milestone | What was verified |
|---|---|---|
| Complete | Fixed-size histogram | Compared 18 cases. Large skewed inputs benefited from block-local counting. CUDA Graph replay passed with changed input. [Timings](results/rtx3080/histogram.csv) |
| Complete | Grouped GEMM scheduling | Compared direct lookup, GPU tile maps, and an adapted persistent scheduler at matching tiles. All three replayed with changed device offsets. [CUDA Graph timings](results/rtx3080/grouped-gemm-graph.csv) |
| Complete | Token gather fusion | The representative 16,384-assignment case went from 76 to 44 MiB of peak allocation above resident inputs. [Timings and memory](results/rtx3080/grouped-gemm-gather.csv) |
| Complete | Routed expert forward pass | Measured GPU route preparation, two expert projections, SwiGLU, and weighted combination. FP16/BF16 reference and CUDA Graph checks passed. [Timings and memory](results/rtx3080/moe-forward.csv) |
| Complete | SwiGLU fused into the first projection | The 1,024-token skewed top-4 case, including route preparation, went from 409.43 to 381.26 µs and about 24 to 12 MiB with matched 64×128 tiles. The fused path is opt-in. [Timings and memory](results/rtx3080/moe-forward-epilogue.csv) |

## Open validation

- [x] Compare against vLLM with matching routing, SwiGLU, weights, dtype, and output combination. [RTX 3080 results](results/rtx3080/moe-vllm.csv)
- [x] Re-run selected routed expert workloads on RTX 4090, including the matched-tile SwiGLU epilogue. [RTX 4090 MoE measurements](results/rtx4090/README.md#moe-forward-and-routing)
- [ ] Repeat the matched vLLM comparison with tuned configurations on additional GPUs and measure end-to-end serving effects on more models.
- [ ] Collect runtime results on server-class Hopper and Blackwell GPUs. [Offline compiler targets](results/offline/histogram/compile-targets.csv)
- [x] Evaluate separate projection tiles on held-out token counts. One setting did not generalize across shapes. [Validation](results/rtx3080/moe-tile-validation.csv)

## Watch a benchmark as it runs

From the repository root, with the [benchmark environment](README.md#reproduce-the-benchmark) installed:

```bash
mkdir -p results/local
cd results/local
../../.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_forward_bench --epilogue | tee moe-forward-epilogue.log
```

Each completed case prints the configuration, median time in microseconds, and peak allocated bytes. The benchmark also writes `moe-forward-epilogue.csv`.
