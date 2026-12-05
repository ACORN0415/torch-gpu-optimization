# Development progress

[한국어](PROGRESS.ko.md)

The measured results below come from an RTX 3080. Each milestone links to the corresponding raw benchmark. The repository also includes test programs that print each completed test or benchmark case as it runs.

| Status | Milestone | What was verified |
|---|---|---|
| Complete | Fixed-size histogram | Compared 18 cases. Large skewed inputs benefited from block-local counting. CUDA Graph replay passed with changed input. [Timings](results/rtx3080/histogram.csv) |
| Complete | Grouped GEMM scheduling | Compared direct lookup, GPU tile maps, and an adapted persistent scheduler at matching tiles. All three replayed with changed device offsets. [CUDA Graph timings](results/rtx3080/grouped-gemm-graph.csv) |
| Complete | Token gather fusion | The representative 16,384-assignment case went from 76 to 44 MiB of peak allocation above resident inputs. [Timings and memory](results/rtx3080/grouped-gemm-gather.csv) |
| Complete | Routed expert forward pass | Measured GPU route preparation, two expert projections, SwiGLU, and weighted combination. FP16/BF16 reference and CUDA Graph checks passed. [Timings and memory](results/rtx3080/moe-forward.csv) |
| Complete | SwiGLU fused into the first projection | The 1,024-token skewed top-4 case, including route preparation, went from 409.43 to 381.26 µs and about 24 to 12 MiB with matched 64×128 tiles. The fused path is opt-in. [Timings and memory](results/rtx3080/moe-forward-epilogue.csv) |

## Open validation

- [x] Compare against vLLM with matching routing, SwiGLU, weights, dtype, and output combination. [RTX 3080 results](results/rtx3080/moe-vllm.csv)
- [ ] Measure the same routed workloads on additional GPU architectures.
- [x] Evaluate separate projection tiles on held-out token counts. One setting did not generalize across shapes. [Validation](results/rtx3080/moe-tile-validation.csv)

## Watch a benchmark as it runs

From the repository root, with the [benchmark environment](README.md#reproduce-the-benchmark) installed:

```bash
mkdir -p results/local
cd results/local
../../.venv/bin/python -u -m torch_gpu_optimization.moe.benchmarks.moe_forward_bench --epilogue | tee moe-forward-epilogue.log
```

Each completed case prints the configuration, median time in microseconds, and peak allocated bytes. The benchmark also writes `moe-forward-epilogue.csv`.
