# SDDMM query tile reuse on RTX 3080

[한국어](README.ko.md)

[Ziggs (PACT 2026)](https://pact2026.github.io/program/papers/pact26-final141.pdf) groups attention blocks and schedules reuse of both operands in shared memory. This experiment adapts the same-query reuse idea to the existing Triton hybrid SDDMM. Two selected 16×16 tiles that share a query block can share the query load in a 16×32 tensor core tile. The key columns can be noncontiguous. Every score uses its existing mapping to the original CSR position. Singleton tiles use the 16×16 path inside the paired kernel. The edge fallback and its launch are identical for both methods. The plan uses stable row grouping and an optional two-column tile-pair list.

Three seeds run in separate processes at sizes 1024, 4096 and 8192, with BF16 input widths 64 and 128 and FP32 scores. The band pattern has eight neighboring dense tiles per block row. The mixed pattern has five randomly selected dense tiles and eight additional candidate edge draws per row. Singleton uses one dense tile per block row. The dense-tile classifier, feature inputs, output order and reference are shared. Graph batches are interleaved over seven rounds of 50 replays. Planning and upload are outside Graph timing. The CSV records CPU pair-build time and additional pair bytes. Both paths create the same number of score output elements.

Focused checks cover FP16 and BF16, odd feature widths and dimensions, feature permutations, paired and singleton tiles, mixed and SIMT-only masks and changed-input CUDA Graph replay. The sweep independently compares outputs against sampled FP64 dots cast to FP32. RTX 3080, driver 610.88, Nsight Systems 2025.5.2. Source commit `d440b0f`. Library versions are in the CSVs.

```sh
for size in 1024 4096 8192; do
  for seed in 1 2 3; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --size "$size" --seed "$seed" --out "$size-$seed.csv"
  done
done
for mode in independent paired; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda --sample=none \
    -o "$mode" python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reuse_bench --profile "$mode"
done
```

## Results

CUDA Graph times in µs, median across three independent process medians.

| Size | Pattern | Feature width | Independent | Paired | Seeds faster |
|---|---|---:|---:|---:|---:|
| 1024 | band | 64 | 10.01 | 8.81 | 3/3 |
| 1024 | band | 128 | 9.85 | 9.32 | 3/3 |
| 1024 | mixed | 64 | 10.26 | 9.79 | 3/3 |
| 1024 | mixed | 128 | 11.12 | 11.02 | 2/3 |
| 1024 | singleton | 64 | 8.46 | 8.64 | 1/3 |
| 1024 | singleton | 128 | 8.27 | 8.42 | 1/3 |
| 4096 | band | 64 | 15.18 | 12.49 | 3/3 |
| 4096 | band | 128 | 20.37 | 14.44 | 3/3 |
| 4096 | mixed | 64 | 17.00 | 14.91 | 3/3 |
| 4096 | mixed | 128 | 21.91 | 18.86 | 3/3 |
| 4096 | singleton | 64 | 8.13 | 8.27 | 1/3 |
| 4096 | singleton | 128 | 8.64 | 9.07 | 1/3 |
| 8192 | band | 64 | 27.03 | 20.48 | 3/3 |
| 8192 | band | 128 | 34.34 | 23.65 | 3/3 |
| 8192 | mixed | 64 | 30.82 | 27.32 | 3/3 |
| 8192 | mixed | 128 | 38.15 | 32.77 | 3/3 |
| 8192 | singleton | 64 | 9.75 | 9.99 | 1/3 |
| 8192 | singleton | 128 | 9.95 | 10.94 | 0/3 |

At size 4096 and width 128 on the band mask, Nsight Systems records one CUDA kernel per call and a kernel median of 18.32 → 13.31 µs over 32 calls. The 2048 original tile programs become 1024 two-tile programs, using 8 KiB of additional schedule metadata. Pairing adds overhead where every tile is alone, so the optional schedule is explicitly supplied. The comparison measures this static SDDMM stage with synthetic masks.

[Query reuse with four tiles per program](four-tiles/)

[Reuse along the key axis with original CSR output order](key-groups/)
