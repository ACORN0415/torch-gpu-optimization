# Producing aligned V directly from packed QKV projection

[한국어](README.ko.md)

The previous V row-pitch experiment kept projection outside the measured pipeline. Here one BF16 matrix multiplication produces Q, K and V, and CSR attention consumes views of its output. We compare the complete pipeline against the projection alone. The latter excludes any downstream V copy.

The input width to the projection is 192, Q/K width is 33, and V width is 65 or 81. All layouts share the same input and weights. Attention plans and output buffers are resident. The tested layouts are compact packing, 16-element alignment of all feature starts and the row stride, 16-element alignment of just the V start and row stride, and a matched layout with the same row pitch and Q/K offsets but an unaligned V start. The fifth route uses that matched layout followed by a copy to an aligned V buffer. The matched layout pair isolates the V start within the same GEMM dimensions. Comparing the all-aligned and V-only layouts also changes Q/K offsets and GEMM width.

On RTX 3080, the test uses three seeds and nine shuffled timing rounds, each replaying two 32-call CUDA Graphs per candidate and measured stage. Reduced-precision BF16 GEMM accumulation is disabled. Attention outputs are compared across all rows against an untiled reference on the same projected values. Sample rows are also compared against FP64 attention over the kernel's inputs and against independent FP64 projection rounded to BF16. Graph replay validation changes the source, overwrites projection and output buffers, and checks again.

## Results

Each cell is the best three-seed median pipeline latency within its layout, across four hybrid schedules. The matched layout pair uses the same projection width and Q/K placement. Moving V to a 16-element boundary reduced its latency by 14.72–31.06% across all six cases. Direct V-only alignment was faster than doing a copy after the matched projection in five cases.

| Mask | V width | Compact | All aligned | V-only aligned | Matched unaligned | Matched plus copy |
|---|---:|---:|---:|---:|---:|---:|
| bcsstk18 | 65 | 112.94 µs | 76.30 µs | 97.86 µs | 117.20 µs | 101.26 µs |
| bcsstk18 | 81 | 111.60 µs | 72.16 µs | 85.04 µs | 103.63 µs | 93.12 µs |
| wiki-Vote | 65 | 164.91 µs | 101.65 µs | 132.83 µs | 157.89 µs | 137.10 µs |
| wiki-Vote | 81 | 174.32 µs | 106.53 µs | 132.29 µs | 166.40 µs | 147.60 µs |
| Synthetic | 65 | 91.15 µs | 54.42 µs | 63.21 µs | 74.13 µs | 61.02 µs |
| Synthetic | 81 | 94.14 µs | 62.22 µs | 65.14 µs | 94.48 µs | 65.95 µs |

Aligning all three starts was fastest in all six cases, with 32.44–40.30% lower latency than compact. V-only alignment reduced packed weight and projection-buffer sizes by 8.33–9.09% relative to all-aligned, at a latency increase of 4.69–30.68%. The figures cover SM86, two feature widths and resident plans.

In the matched V=65 synthetic trace, the two layouts used the same GEMM kernel and geometry at 20.39 and 20.29 µs. Aligning V changed the two-warp attention kernel from 61.54 to 42.26 µs and from 255 to 218 registers per thread. Copying V after projection added a 5.09 µs kernel. All-aligned attention used 168 registers and took 40.40 µs. These are median kernel times in the trace.

## Reproduction

Set `experiment` to this directory and `matrices` to a bash array of the three [inputs](fixtures.sha256). The synthetic fixture is available from the [two-pool generator](../mixed-window-limit/make_fixtures.py). Run from the repository root.

```bash
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/bench.py" \
  --matrices "${matrices[@]}" --out "$experiment/timings.csv"
python "$experiment/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
```

Profile one fixture, one width and one seed with a name such as `--profile v-16:v-tiles-w2` and Nsight Systems configured for CUDA Graph nodes and `cudaProfilerApi` capture. GPU runs used the shared lock and checked the compute process list before launch. We excluded packed-weight creation, plan upload and first-time compilation. Windows telemetry was not continuously sampled.

[Raw timings](timings.csv) · [Paired results](summary.csv) · [Nsight launches](nsys-kernels.csv) · [GPU telemetry](telemetry.csv)
