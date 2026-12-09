# Tiling the Tensor Core value product in CSR attention

[한국어](README.ko.md)

`sampled_csr_attention_hybrid(..., split_window_values=True)` divides the Tensor Core window's value product into a 64-column tile and a padded tail tile when V is wider than 64. The window computes QK probabilities once and reuses both BF16 components for each value tile. The tail uses 16, 32 or 64 columns with a mask for the actual width. It writes directly into the final output. The option applies to mixed and standalone window kernels and leaves the SIMT remainder's scheduling unchanged.

## Method

The RTX 3080 comparison used BF16 Q/K width 33, BF16 V widths 64, 65 and 96, a shared FP32 output buffer, and resident plans. V=64 serves as the control since both paths then use one tile. Each of three seeds used nine shuffled timing rounds with two replays of a separate 32-call CUDA Graph for each candidate. Full, split and 64-key-limited hybrid launch paths each used two or four warps for CSR and mixed kernels. Standalone Tensor Core window kernels use four warps. Eager and replay agreed with CSR across all rows and with an FP64 reference on sampled rows. The pitched check also covers V widths 65, 96 and 113, including caller-provided BF16 output.

## Results

The baseline uses a padded 128-column Tensor Core value tile at V=65 and V=96. The tiled route used 16 and 32 columns respectively for the tail. For two-warp full mixed, the median paired gain across the four masks was 26.26–40.25% at V=65 and 37.58–50.40% at V=96. At V=65, a previously available configuration still gave the lowest median on each mask. At V=96, adding the tiled route improved the best existing median on all four masks.

| Input at V=96 | Best existing latency | Best with V tiling available | Latency reduction |
|---|---:|---:|---:|
| bcsstk16 | 81.14 µs | 75.98 µs | 6.35% |
| bcsstk17 | 80.09 µs | 67.15 µs | 16.16% |
| Mixed 32/128-key pools | 30.06 µs | 29.38 µs | 2.29% |
| Mixed 64/128-key pools | 35.28 µs | 30.78 µs | 12.74% |

The rows compare the lowest three-seed median each time, across CSR and all evaluated hybrid schedules and warp counts. V tiling remains opt-in. The four masks and one GPU do not establish a general width policy.

Nsight reported 40→24 KiB of shared memory per CTA in all three paired two-warp full-mixed traces, with the same grid sizes and launch counts. At V=96, register use fell from 212 to 135 per thread in the 64/128-key synthetic mask and stayed at 255 in bcsstk16. These traces record launch resources. Achieved occupancy was outside their scope.

## Reproduction

Set `experiment` to this directory and `matrices` to a bash array of the four [input archives](fixtures.sha256). The [previous fixture generator](../mixed-window-limit/make_fixtures.py) regenerates both synthetic masks. From the repository root run the following.

```bash
export PYTHONPATH="$PWD/src"
flock -x /tmp/rtx3080-research.lock python "$experiment/../resident-probe/bench.py" \
  --steady-only --paired-warps --paired-window-values --value-widths 64 65 96 \
  --matrices "${matrices[@]}" --out "$experiment/timings.csv"
python "$experiment/summarize.py" "$experiment/timings.csv" "$experiment/summary.csv"
```

For Nsight Systems, pass one fixture, one width and one seed, and choose the baseline with `--profile hybrid-mixed-w2` or the tiled launch with `--profile hybrid-mixed-split-v-w2`. Use the `cudaProfilerApi` capture range and node-level CUDA Graph tracing. Timing, correctness and profiling used the shared lock and checked CUDA compute processes before launching. Plan preparation, upload and initial compilation were excluded. Windows telemetry was not continuously sampled.

[Raw timings](timings.csv) · [Paired results](summary.csv) · [Nsight launches](nsys-kernels.csv) · [Pitched correctness](pitch-check.txt) · [GPU telemetry](telemetry.csv)
