# Direct BF16 output for hybrid CSR attention

[한국어](README.ko.md)

Set `output_dtype=torch.bfloat16` to write the Tensor Core window, SIMT remainder and empty rows into a BF16 output buffer. The QK and weighted-value reductions still accumulate in FP32. The default return type is FP32. The benchmark compares direct storage with the same hybrid call producing FP32 followed by PyTorch's BF16 conversion.

The mixed fixture uses two-warp single-grid execution at V width 67 with Tensor Core coverage of 32,768 out of 65,536 edges. The fully clustered fixture runs Tensor Core windows at V width 64. The bcsstk17 mask uses adaptive 32/64/128-key planning and two-warp single-grid execution at V width 64. The masks use synthetic BF16 Q/K/V features. Each result pools 36 timing batches per method and clock over three seeded processes, averaging 12 calls per batch. The bcsstk17 result includes 36 additional batches from three repeat processes. Graph timing uses CUDA events and eager timing uses synchronized wall clock. Incremental peak measures warmed PyTorch tensor allocation and excludes the fixed inputs, cached plan and allocator reservations.

RTX 3080, PyTorch 2.14.1+cu126, Triton 3.8.0, source `10c59d5`.

## Results

Cells compare FP32 output plus conversion with direct BF16. Latency is the pooled median in µs.

| Mask | Graph | Eager | Incremental peak (KiB) |
| --- | ---: | ---: | ---: |
| Mixed, V=67 | 23.08 → 19.33 | 118.18 → 87.92 | 1608 → 536 |
| Clustered, V=64 | 13.05 → 11.35 | 104.54 → 70.61 | 1536 → 512 |
| bcsstk17, V=64 | 59.35 → 53.76 | 128.87 → 102.14 | 4418 → 1674 |

Direct output reduced the incremental peak by 67% for the synthetic masks and 62% for bcsstk17. All twelve processes reported bitwise equality against the PyTorch cast. The focused tests also matched changed-input replay and covered internal and external empty rows, SIMT-only and oversized remainders, and separate or fused fill.

One initial bcsstk17 process measured unusually long Graph replays (277.97 µs cast, 396.16 µs direct). We reran all three bcsstk17 seeds in fresh processes and retained every sample. Direct output won five of six per-process Graph medians and all six eager medians on that mask.

In 32 mixed-mask Graph replays Nsight measured a single 15.67 µs median hybrid kernel for direct BF16. FP32 plus conversion ran a 16.32 µs hybrid kernel and a 1.89 µs cast kernel at the median.

[Direct stores](direct-bf16-output.csv) · [FP32 plus conversion](cast-bf16-output.csv)

## Reproduce

```sh
python -c 'import torch; from torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench import check_attention_windows, check_attention_window_output; torch.manual_seed(812); check_attention_windows(); check_attention_window_output()'
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --compare-output hybrid-window-one-w2 \
    --window-fixture mixed --value-dtype bf16 --value-width 67 --phase "$phase" --out "mixed-v67-$phase"
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --compare-output hybrid-window-attention \
    --window-fixture clustered --value-dtype bf16 --value-width 64 --phase "$phase" --out "clustered-v64-$phase"
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --compare-output hybrid-window-one-w2 \
    --matrix /path/to/bcsstk17.tar.gz --window-key-tile 128 --window-adaptive-keys \
    --value-dtype bf16 --value-width 64 --phase "$phase" --out "bcsstk17-v64-$phase"
done
nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --cuda-graph-trace=node \
  --sample=none -o hybrid-direct python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench \
  --compare-output hybrid-window-one-w2 --window-fixture mixed --value-dtype bf16 --value-width 67 \
  --phase 1 --profile-clock graph-gpu --profile direct-bf16-output --out profile-direct
nsys stats --report cuda_gpu_kern_sum --format csv hybrid-direct.nsys-rep
```

[Correctness checks](correctness.txt)
