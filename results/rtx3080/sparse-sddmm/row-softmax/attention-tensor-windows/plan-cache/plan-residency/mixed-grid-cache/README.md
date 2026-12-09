# Reusing mixed CSR attention launch geometry

[한국어](README.ko.md)

Mixed CSR attention previously rebuilt the SIMT degree-band tiles, row endpoints, CTA endpoints and heavy-row placement on every call. The implementation now reuses this metadata with a bounded 128-entry host cache. Its keys and values contain Python integers, strings and tuples, and retain no plan tensors. GPU kernel arguments, grid shape and fallback decisions are unchanged.

## RTX 3080 results

The benchmark compares the current code against the inline geometry calculation from commit `1b5e7e6`. Four masks, three seeds and two launch options (default mixed and interleave with degree cutoff 128) give 24 paired conditions. Inputs use compact BF16 Q/K width 33 and V width 67, a caller-owned FP32 output and resident plans. Eleven shuffled rounds measure 128 eager submissions, synchronized eager wall time, 32-call Graph capture and replay. The eager timed loop checks that every cache-path call hits the same geometry entry. Results below give medians across paired conditions. Positive values indicate a reduction.

| Metric | Median change | Cases faster | Min to max |
|---|---:|---:|---:|
| Host submission time | 16.16% | 21/24 | −14.76% to +32.98% |
| Synchronized eager time | 1.16% | 18/24 | −15.01% to +17.49% |
| Graph capture time | 15.25% | 20/24 | −20.94% to +33.54% |
| Graph replay time | 0.07% | 16/24 | −5.41% to +18.79% |

The isolated host calculation took 5.42–25.20 µs per call, while lookup took 0.09–0.21 µs on the tested keys. Host timing was variable, and the replay differences should not be interpreted as a GPU kernel speedup. After changing Q and V, all cached results matched the inline implementation exactly in eager and replay. Sampled rows matched FP64.

The Nsight traces for bcsstk14 recorded the same 128 mixed-kernel invocations in one graph for both implementations. Each invocation used 200 CTAs, 128 threads per CTA, 255 registers per thread and 40 KiB of shared memory per CTA. The broader correctness check also covered long and empty rows, heavy CTA reordering, mixed key limits, value tiling and caller outputs.

## Reproduction

Set `experiment` to this directory and `matrices` to a bash array of the four [input archives](fixtures.sha256). From the repository root, extract the original implementation to a scratch file.

```bash
export PYTHONPATH="$PWD/src"
baseline=$(mktemp --suffix=.py)
git show 1b5e7e6:src/torch_gpu_optimization/sparse/attention/sparse_attention_hybrid.py > "$baseline"
flock -x /tmp/rtx3080-research.lock python "$experiment/bench.py" \
  --baseline "$baseline" --matrices "${matrices[@]}" --out "$experiment/timings.csv"
python "$experiment/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
python "$experiment/bench_host.py" --matrices "${matrices[@]}" --out "$experiment/grid-cpu.csv"
```

To profile, pass one fixture and seed with `--profile mixed:inline` or `--profile mixed:cache` and enable Nsight Systems CUDA Graph node tracing and the `cudaProfilerApi` capture range. GPU timing and profiling used the shared lock after checking the CUDA compute process list. Windows telemetry was not continuously sampled. The recorded results are for a warm cache and resident plans.

[Raw timings](timings.csv) · [Matched pairs](summary.csv) · [Host-only measurements](grid-cpu.csv) · [Nsight launches](nsys-kernels.csv) · [Correctness check](pitch-check.txt) · [GPU telemetry](telemetry.csv)
