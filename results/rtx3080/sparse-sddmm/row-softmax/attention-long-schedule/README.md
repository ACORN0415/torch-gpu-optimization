# Online scheduling for long CSR attention rows on RTX 3080

[한국어](README.ko.md)

The hybrid CSR attention kernel streams long SIMT rows through online softmax in 32-edge steps with 16-feature QK chunks. The automatic schedule selects this path when the padded maximum residual row degree is at least 512 and the previous whole-row tile has exactly 32,768 elements. When selected, residual rows longer than 32 edges stream, and shorter residual rows use the same QK chunk width. Tensor Core windows keep their existing schedule. The `whole` option reproduces the previous policy, including its two-pass fallback above the tile limit. The `online` option also allows streaming above the limit.

The warm experiment covered 24 combinations of matrix, QK width, and seed on three public masks, six short-degree controls on two additional public masks, and six synthetic split/mixed combinations. Q and K were pitched BF16 views, V was BF16 with logical width 32, and the output was FP32. Each condition used nine shuffled rounds of 32 CUDA Graph replays. The table reports medians of the two per-seed medians for the six public pairs in which `auto` changed the schedule.

| Matrix | QK width | Whole (µs) | Auto (µs) | Incremental peak (whole → auto) |
|---|---:|---:|---:|---:|
| ca-AstroPh | 33 | 182.47 | 142.21 | 16.27 → 16.27 MiB |
| email-Eu-core | 33 | 50.96 | 39.27 | 0.123 → 0.123 MiB |
| wiki-Vote | 17 | 77.60 | 49.94 | 1.013 → 1.013 MiB |

All six switched pairs improved, with a median paired reduction of 22.9%. Incremental peak includes live output and internal tensors allocated through PyTorch during a warm call. Prepared inputs, allocator reserves, and Graph pools are excluded. Outside the automatic region the previous schedule remains selected, so those latency deltas include run-to-run variance between equivalent paths. Explicit online reduced peak from 339,968 to 262,144 bytes on the degree-513 synthetic mixed fixture. At width 33 it reduced warm graph time from 79.26 to 48.02 µs, while at width 128 it increased from 76.35 to 82.77 µs. Explicit online also increased width-128 email-Eu-core time from 36.60 to 46.81 µs.

With a separate, empty Triton cache for each process, width-33 ca-AstroPh took 6.651 → 2.853 s for seed 57 and 6.239 → 2.904 s for seed 83. This synchronized first call includes CUDA dispatch and Triton compilation. Nsight Systems recorded one `_packed_attention` kernel per real-mask replay, with median kernel duration decreasing from 185.02 to 143.16 µs. On the synthetic mixed fixture, the explicit online path used one mixed kernel per replay and the previous fallback used four. All measurements used one shared RTX 3080.

The GPU check passed 56 pitched attention and changed-input Graph cases plus eight invalid-input checks. A separate CPU Triton review compared 60 outputs across degree boundaries and found all 20 auto comparisons matched the selected schedule bit for bit. Benchmark validation uses FP64 on up to 64 sampled rows plus the eight longest rows, including a replay after mutating Q, K and V and poisoning the output.

```sh
export PYTHONPATH="$PWD/src"
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_long_row_bench \
  --matrices results/local/spmm-matrices/{ca-AstroPh.txt.gz,wiki-Vote.txt.gz,email-Eu-core.txt.gz} \
  --widths 17 33 79 128 --value-widths 32 --seeds 57 83 --pitched --out /tmp/long-row.csv
for schedule in whole auto; do
  TRITON_CACHE_DIR="$(mktemp -d)" \
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_long_row_bench \
    --matrices results/local/spmm-matrices/ca-AstroPh.txt.gz --widths 33 --value-widths 32 \
    --seeds 57 --pitched --cold "$schedule" --out "/tmp/long-row-$schedule.csv"
done
```

[Warm public pairs](primary.csv) · [Short-degree controls](control.csv) · [Synthetic mixed and split](mixed.csv) · [Mixed path at the automatic boundary](mixed-limit.csv) · [Cold calls](cold.csv) · [Environment](environment.txt)

The previously interrupted width-33 ca-AstroPh projection-to-attention fixture finished in 12.84 s in this follow-up process with a shared Triton cache. The 12 paired configurations are recorded with their per-mode timing. [Recovery CSV](projection-recovery.csv) · [Process log](projection-recovery.log)
