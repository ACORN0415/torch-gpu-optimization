# Compact SIMT tail indices for hybrid SDDMM

[한국어](README.ko.md)

In `make_hybrid_plan(..., compact_tail=True)`, groups of eight SIMT edges store one int32 base row and uint8 or uint16 row deltas when their range permits. Tile-ordered tails use the minimum row of the group, including when rows appear out of order. Columns use the smallest supported unsigned type that holds the largest column ID. Wide indices can fall back to int32 independently. Tails with at most two edges retain int32 rows to avoid making their row metadata larger. The CSR output positions and Tensor Core work are identical for each indexed and compressed pair.

## RTX 3080 results

Latency is in µs. Each column is the pooled median of 27 timing batches across three processes with different seeds. A batch replays a 16-call CUDA Graph twice. Every method uses BF16 inputs with feature width 128 and FP32 output. The dense tile threshold is 64 valid positions per 16×16 tile.

| Mask | Compact SIMT | Panel tile order | Tile compressed | Panel CSR order | CSR compressed |
| --- | ---: | ---: | ---: | ---: | ---: |
| panel-mixed | 10.94 | 9.60 | 9.70 | 8.67 | 8.80 |
| bcsstk17 | 50.08 | 38.78 | 39.07 | 38.69 | 38.94 |
| ca-GrQc | 7.04 | 7.04 | 7.14 | 7.01 | 7.14 |
| p2p-Gnutella31 | 40.35 | 40.13 | 39.81 | 40.42 | 39.74 |
| wiki-Vote | 14.43 | 20.16 | 20.64 | 18.66 | 19.20 |

The measured masks saved 56.25% of tail row and column metadata, rounded to two decimals. Byte counts include row bases and exclude CSR destinations. On bcsstk17 the tail indices shrank from 482,992 to 211,310 bytes and the total plan from 3,910,560 to 3,638,878 bytes, a 6.9% reduction. The bcsstk17 mixed plan was about 0.3 µs slower with compression. On p2p-Gnutella31, where all edges went to SIMT, the compressed plan saved about 650 KiB and its pooled median was slightly lower. The option defaults to off.

All 90 timed combinations passed the FP64 sampled-dot reference cast to FP32 and replay after changing the input. The maximum initial absolute error was 1.53e-5. FP16 and BF16 checks covered an odd feature width, mixed and all-SIMT masks, a wide row span and a wide column ID, a single edge, all-dense work, and an empty mask. They matched raw-index outputs exactly. An independent CPU review verified row encoding in 576 boundary cases and decoded 128 plans against their raw-index counterparts. [GPU checks](correctness.txt)

## Nsight Systems

At bcsstk17, 32 individually replayed graphs per method showed a SIMT node median of 14.69 → 15.01 µs in tile order and 14.70 → 14.96 µs in CSR order. The Tensor Core node medians stayed within 25.09–25.17 µs. These are separate measurements of individual nodes. [Profiles](profile/)

## Reproduce

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2, source `a59982e`.

```bash
for seed in 1 2 3; do
  OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
    --minimum 64 --tail-sweep --seed "$seed" --out "seed-$seed.csv"
done
PYTHONPATH=src python results/rtx3080/sparse-sddmm/panel-local-keys/compact-tail/check.py
for method in panel panel-compact panel-csr panel-csr-compact; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
    --cuda-graph-trace=node --sample=none -o "case1-$method" \
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_panel_bench --matrix-dir /path/to/matrices \
      --minimum 64 --tail-sweep --case 1 --profile "$method"
  nsys stats --report cuda_gpu_kern_sum --format csv "case1-$method.nsys-rep"
done
```

[Seed 1](seed-1.csv) · [Seed 2](seed-2.csv) · [Seed 3](seed-3.csv)
