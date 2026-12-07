# Aligning the V row pitch for CSR attention

[한국어](README.ko.md)

The previous value tiling experiment used compact V rows. This experiment keeps every logical BF16 V value identical and compares compact rows with a padded view whose row stride is a multiple of 16 BF16 elements. Q, K, plan, and the FP32 output layout stay the same. Padded columns contain NaNs so an accidental read can surface in numerical validation.

## Method

The RTX 3080 comparison covers V widths 65, 81 and 97 with Q/K width 33. It uses the two-key-pool synthetic mask and real bcsstk18 and wiki-Vote masks. It compares online CSR, full mixed, mixed with a 64-key limit, and full mixed with tiled V at two and four warps. The same three seeds each used nine shuffled timing rounds. Each round replayed each 32-call CUDA Graph twice.

Plans and buffers were kept resident. Every eager and graph output was compared across all rows to the CSR baseline. Sampled rows, including the eight highest-degree rows, were compared to FP64. Graph inputs were changed in place before replay, then the aligned copy was refreshed. Copy time is measured separately with a graph that copies compact V into the same preallocated aligned view. It excludes allocation, producer cost, and first-call effects. Break-even is the copy latency divided by the matching per-call saving, rounded up per seed. It is only reported when the aligned variant saved time in every seed. The memory delta assumes that the aligned buffer replaces the compact one.

## Results

The best aligned configuration beat the best compact configuration in all nine mask-width combinations by 15.39–32.97%. The table uses the lowest three-seed median within each layout. Adding one separately timed copy to each aligned call gives the estimated savings shown. The experiment did not time a combined copy-plus-attention graph.

| Mask | Width | Best compact | Best aligned | Copy | Estimated saving with copy |
|---|---:|---:|---:|---:|---:|
| bcsstk18 | 65 | 77.94 µs | 62.00 µs | 4.64 µs | 14.49% |
| bcsstk18 | 81 | 75.81 µs | 55.78 µs | 4.78 µs | 20.11% |
| bcsstk18 | 97 | 79.42 µs | 67.20 µs | 5.97 µs | 7.88% |
| wiki-Vote | 65 | 134.90 µs | 109.79 µs | 4.21 µs | 15.49% |
| wiki-Vote | 81 | 143.49 µs | 116.00 µs | 3.84 µs | 16.48% |
| wiki-Vote | 97 | 138.53 µs | 112.01 µs | 4.53 µs | 15.87% |
| Synthetic | 65 | 51.54 µs | 34.54 µs | 3.50 µs | 26.17% |
| Synthetic | 81 | 53.92 µs | 38.65 µs | 3.71 µs | 21.43% |
| Synthetic | 97 | 53.87 µs | 42.14 µs | 4.35 µs | 13.69% |

For bcsstk18 the best aligned path used the mixed key limit at V=65 and V=97, and split V at V=81. On wiki-Vote it used online CSR with four warps at all three widths. On the synthetic masks, aligned CSR with two warps was slower at V=81 and V=97, although the best aligned hybrid path was faster than every compact candidate. Replacing compact V with aligned V adds 240 KiB on the synthetic input, about 350 KiB on bcsstk18, and about 243 KiB on wiki-Vote. The comparison covers resident metadata and one GPU.

At V=65 the Nsight traces showed the same CTA counts and shared-memory allocation for the compact and aligned launches of each route. The two-warp tiled route on bcsstk18 went from 171.52 to 88.48 µs of median traced kernel duration with the same 255 registers per thread. On the synthetic mask the corresponding launch used 222 registers per thread with the aligned layout versus 255 with compact V. The traces do not isolate memory transaction counts.

## Reproduction

From the repository root, set `experiment` to this directory and `matrices` to a bash array containing the three [input archives](fixtures.sha256). The [synthetic fixture generator](../mixed-window-limit/make_fixtures.py) can recreate the two-pool case.

```bash
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/bench.py" \
  --matrices "${matrices[@]}" --out "$experiment/timings.csv"
python "$experiment/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
```

Profile one fixture, width and seed with a route such as `--profile mixed-v64:2:aligned`. Use Nsight Systems with the `cudaProfilerApi` capture range and CUDA Graph node tracing. Timing and traces used the shared lock and checked for CUDA compute processes before launch. Windows GPU telemetry was not continuously sampled.

[Raw timings](timings.csv) · [Paired results](summary.csv) · [Nsight launches](nsys-kernels.csv) · [GPU telemetry](telemetry.csv)
