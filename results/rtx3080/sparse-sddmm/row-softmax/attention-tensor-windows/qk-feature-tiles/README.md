# QK feature tiles in Tensor Core CSR attention

[한국어](README.ko.md)

The hybrid attention API accepts `qk_tile=16`, `32`, or `64` for the Tensor Core QK product. Each output accumulates in FP32 across independent, masked feature chunks. The SIMT remainder retains its existing QK algorithm and tile. The single-grid path compiles both branches into one kernel, so a resource change in the window branch can affect the whole launch.

The matched benchmark requests two-warp single-grid execution and FP32 output with BF16 Q/K/V. It varies only the Tensor Core QK chunk size while keeping each mask and plan fixed. The odd QK width is 93 and V width is 64 for the variable-key fixture. Three seeded processes each contribute 12 batches of 12 calls per method and timing mode. The graph measures CUDA events and the eager clock measures synchronized wall time.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, source `7542bc6`.

## Results

Pooled CUDA Graph / eager medians in µs. The variable-key case includes another 36 batches per method and mode from three fresh processes. One of the original processes recorded roughly 80 µs Graph medians for every variant, and its batches remain in the table.

| Mask and widths | QK tile 16 | QK tile 32 | QK tile 64 |
| --- | ---: | ---: | ---: |
| Mixed, QK=64 / V=67 | 21.12 / 81.90 | 21.08 / 81.69 | 20.74 / 82.49 |
| Variable keys, QK=93 / V=64 | 24.28 / 86.87 | 24.58 / 88.57 | 23.85 / 84.81 |
| bcsstk17, QK=64 / V=64 | 55.04 / 105.84 | 54.40 / 101.10 | 55.04 / 102.31 |

At QK width 93, tile 64 lowered the pooled Graph median by 3.0% against tile 32 and was faster in all six per-process Graph medians. At bcsstk17, tile 32 led both other tiles in all three processes for both timing modes. At QK width 64 on the mixed mask, differences in the pooled medians were below 2%. The default remains 32.

Across the timing runs, the maximum absolute deviation from the FP64-based reference was below 1.5e-5. Warm incremental tensor allocation was identical across tiles within each mask. The separate GPU checks cover odd QK and V widths, both launch modes and changed-input Graph replay.

In 32 bcsstk17 Graph replays per capture, Nsight measured one kernel per call and median kernel times of 53.86, 52.76 and 53.80 µs for tiles 16, 32 and 64. The kernels used 202, 204 and 204 registers per thread, respectively, with 24 KiB dynamic shared memory per block and zero bytes of local memory per thread. These resource counts alone do not identify the latency cause.

[Tile 16](hybrid-window-qk16.csv) · [Tile 32](hybrid-window-qk32.csv) · [Tile 64](hybrid-window-qk64.csv)

## Reproduce

```sh
python -c 'import torch; from torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench import check_attention_windows, check_attention_window_output; torch.manual_seed(812); check_attention_windows(); check_attention_window_output()'
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-qk-sweep --window-fixture mixed \
    --value-dtype bf16 --value-width 67 --phase "$phase" --out "mixed-d64-v67-$phase"
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-qk-sweep --window-fixture variable-keys \
    --window-key-tile 128 --window-adaptive-keys --window-feature-width 93 \
    --value-dtype bf16 --value-width 64 --phase "$phase" --out "variable-d93-v64-$phase"
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-qk-sweep --matrix /path/to/bcsstk17.tar.gz \
    --window-key-tile 128 --window-adaptive-keys --value-dtype bf16 --value-width 64 \
    --phase "$phase" --out "bcsstk17-d64-v64-$phase"
done
```

For the three variable-key repeat runs, run its command again with the same phases and change the output prefix to `variable-repeat-d93-v64`.

To trace a configuration, add `--profile-clock graph-gpu --profile hybrid-window-qk32` and run under Nsight Systems with `--trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop`.

[Correctness checks](correctness.txt) · [Kernel launch resources](launch-resources.csv)
