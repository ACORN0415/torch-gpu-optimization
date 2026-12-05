# Packed residual rows in hybrid Tensor Core SpMM

[한국어](README.ko.md)

`pack_spmm_residual_rows` takes a fixed CPU hybrid CSR plan. It preserves the Tensor Core windows, puts short nonempty rows first in the residual IDs, and keeps the remaining nonempty and empty rows separate. Short rows are reduced in groups, longer rows stream through the original CSR loop, and empty rows use the existing zero-store path. The result uses the same CSR values and original output row order. The plan replaces the residual row IDs rather than adding a second GPU index array. It requires no partial-output buffer.

The combined grid uses the same two warps throughout. The split control and split packed path use two Tensor Core warps and one residual warp. Each calls the original Tensor Core kernel separately when the plan has windows. The focused checks include compact and prepared weight paths, padded input, odd and aligned output, bias/ReLU, FP16/BF16 and changed-input graph replay. The plan rejects truncated weight tensors before preparation.

The comparison preserves the [native TileSpMM contract](../../tilespmm/) with FP16 operands and an independent FP32 output. Three processes each contribute nine batches of 50 Triton graph replays with rotated method order. TileSpMM uses a mean of 1,000 graph replays in each of those processes. Preparation costs are outside the measured replay interval. RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, source `9581294`, `e71a31f`.

## Results

Median CUDA Graph latency in µs, FP16 input and FP32 output, with 64 output columns for every mask. The two packed columns select the fastest tested configuration in their class; the split control does not pack rows.

| Matrix | Original compact hybrid | Original split hybrid | Hybrid + packed residual | Standalone packed CSR | TileSpMM |
| --- | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 17.55 | 26.79 | **16.97** | 30.78 | 17.83 |
| ca-GrQc | 24.21 | 24.00 | 17.53 | **16.30** | 26.11 |
| ca-HepTh | 53.04 | 44.89 | 40.04 | **36.09** | 59.92 |

The hybrid with packed residuals beat the original compact hybrid on all three matrices. Bcsstk17 had 10,403 Tensor Core rows, and the winning hybrid reduced the compact median from 17.55 to 16.97 µs. It led the existing Triton methods in all three processes and TileSpMM in two. Ca-GrQc and ca-HepTh had 289 and 139 Tensor Core rows. On both masks, standalone packed CSR was faster than the fused hybrid in all three runs. These measurements support keeping both paths selectable.

For bcsstk17, separate Nsight captures measured one kernel per call and reduced the grid from 1,975 to 1,795 CTAs and kernel median from 16.85 to 16.56 µs. On ca-GrQc the original, packed hybrid and standalone packed kernels measured 24.45, 16.83 and 15.36 µs with grids of 6,287, 3,177 and 3,416 CTAs. All figures are medians of 32 captured kernels. [Nsight summaries](profile/)

## Reproduce

```bash
python -c 'from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_tilespmm_compare_bench import check_packed_residual, check_packed_spmm; check_packed_residual(); check_packed_spmm()'
for phase in 1 2 3; do
  for matrix in bcsstk17.tar.gz ca-GrQc.txt.gz ca-HepTh.txt.gz; do
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_tilespmm_compare_bench --packed-sweep --hybrid-packed-sweep \
      --native /tmp/tilespmm/bin/tilespmm_fp16 --matrix "/path/to/matrices/$matrix" \
      --width 64 --phase "$phase" --out "matched-${matrix%%.*}-w64-$phase"
  done
done
```

[Native build instructions](../../tilespmm/README.md#reproduce) · [CUDA correctness checks](correctness.txt)
