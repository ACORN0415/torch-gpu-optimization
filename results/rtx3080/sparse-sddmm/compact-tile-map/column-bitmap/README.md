# Column bitmap destination maps for SDDMM on RTX 3080

[한국어](README.ko.md)

Each 16 × 16 Tensor Core tile scatters to the original CSR ordinals. The explicit format stores 256 int32 entries per tile, including absent cells. The bitmap format stores one 64-bit header per column (16 occupancy bits and the start of its destination stream) and one int32 ordinal per present cell. Each lane checks its occupancy bit and uses the population count of prior rows to address the ordinal. The output order, Tensor Core dot products and SIMT tail work are identical across layouts.

For `T` tiles with `E` present cells, the bitmap costs `128*T + 4*E` bytes versus `1024*T` for explicit. The optional `make_hybrid_plan(..., column_bitmap=True)` compares against the existing affine and mixed affine layout too and keeps the smallest map. The initial version materialized an explicit CPU map during selection. The direct preparation results below measure its replacement. The benchmark forces all three layouts whenever there are Tensor Core tiles, and records which one the selector would use.

The column-wise storage idea was motivated by the PillarSparse abstract. This implementation applies it to the scatter addresses of an existing Triton SDDMM kernel for Ampere. [PillarSparse, DAC 2026](https://doi.org/10.1145/3770743.3804342)

## Results

The [primary](primary.csv) and [holdout](heldout.csv) sweeps each contain 48 conditions (FP16 and BF16, three widths and two seeds per matrix). The table reports median paired CUDA Graph latency reduction against the existing affine-enabled plan. Positive values indicate faster execution. On these inputs the affine-enabled map had the same storage size as the explicit map. Storage reductions describe persistent plan tensors and exclude inputs, output, allocator rounding and preparation workspace.

| Matrix | Tile cutoff | Explicit → bitmap map (bytes) | Total plan reduction | Graph latency reduction |
|---|---:|---:|---:|---:|
| bcsstk17 | 64 | 2,976,768 → 1,845,200 | 32.80% | 3.13% (12/12 faster) |
| bcsstk17 | 96 | 2,042,880 → 1,440,824 | 22.01% | 1.57% (12/12 faster) |
| cage12 | 64 | 168,960 → 64,288 | 0.84% | 0.05% |
| email-Eu-core | 64 | 77,824 → 34,968 | 26.74% | 0.27% |
| wiki-Vote | 64 | 64,512 → 28,380 | 7.77% | −0.02% |

The remaining three holdout matrices were all-tail at cutoff 96, so the selector kept the original layout. Their timing differences are repeated measurements of the same path. One CPU selection took 8.81 ms for bcsstk17 at cutoff 64 after the explicit build (62.17 ms). The recorded maximum absolute error scaled by FP32 epsilon and sum of product magnitudes was 2.87 across the checked FP64 samples, within the limit of 8. The separate CUDA check passed 96 bitwise comparisons.

For bcsstk17 at cutoff 64, FP16 width 79, Nsight Systems measured 128 calls per layout. The median Tensor Core kernel time fell from 23.03 to 21.86 µs (5.1%), and the median SIMT kernel time was 36.29 versus 36.35 µs. These are individual kernel timings on one RTX 3080. [Explicit profile](explicit-kernel.csv), [bitmap profile](bitmap-kernel.csv)

## Direct CSR preparation

The current `column_bitmap=True` path compares format sizes before building a map. For the bitmap it accumulates a 16-bit occupied-row mask for each tile column and computes column starts by prefix-summing the population counts. A second pass scatters the CSR ordinals to the same compact stream. Both passes process edge coordinates in bounded chunks. Affine tiles still need 16 occupied columns with consecutive CSR ordinals for every row. Equal-size choices keep the existing explicit or affine layout.

The [CPU benchmark](direct-prep.csv) interleaves 15 rounds per workload over seven matrices, three cutoffs and both global and panel-local columns. It compares the full plan built directly with the same plan reconstructed by building the explicit layout before applying the existing compactor. All 42 plan pairs matched field for field. Of the 16 bitmap cases, 13 reduced median setup time, with a median reduction of 0.93%. The other 26 cases had no Tensor Core destinations and a 0.08% median reduction. The peak of allocations tracked by Python and NumPy was nearly identical. These measurements exclude native allocations such as PyTorch tensor storage and are separate from the CUDA payload bytes.

| Matrix | Cutoff | Key order | Explicit then compact | Direct |
|---|---:|---|---:|---:|
| bcsstk17 | 64 | Global | 33.75 ms | 28.34 ms |
| bcsstk17 | 96 | Global | 33.12 ms | 27.49 ms |
| bcsstk17 | 64 | Panel-local | 62.60 ms | 62.17 ms |
| bcsstk17 | 96 | Panel-local | 59.45 ms | 59.29 ms |
| email-Eu-core | 64 | Panel-local | 3.67 ms | 3.53 ms |
| cage12 | 64 | Panel-local | 293.29 ms | 295.99 ms |

The [CUDA check](direct-cuda.log) passed 96 bitwise output comparisons, and the [Graph run](direct-graph.csv) checked 12 further conditions against the explicit layout with changed inputs. Both construction routes use identical CUDA metadata and the same kernel profiled above. [Direct preparation environment](direct-environment.txt)

## Reproduce

Use the SuiteSparse Matrix Market archives and SNAP edge lists identified in `environment.txt`. The commands take their paths directly.

```bash
export PYTHONPATH="$PWD/src"
bench=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_column_mapping_bench
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_column_mapping_check
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,wiki-Vote.txt.gz,email-Eu-core.txt.gz,cage12.tar.gz} \
  --features 32 79 128 --seeds 37 53 --minimum 64 --out primary.csv
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz,ca-GrQc.txt.gz} \
  --features 17 79 257 --seeds 79 101 --minimum 96 --out heldout.csv
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_column_preparation_bench \
  --matrices "$matrix_dir"/{bcsstk17.tar.gz,wiki-Vote.txt.gz,email-Eu-core.txt.gz,cage12.tar.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz,ca-GrQc.txt.gz} \
  --rounds 15 --out direct-prep.csv
for method in explicit bitmap; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
    --cuda-graph-trace=node --sample=none -o "$method" python -m "$bench" \
    --matrices "$matrix_dir/bcsstk17.tar.gz" --features 79 --dtypes fp16 --seeds 37 --minimum 64 \
    --separate --profile "$method"
  nsys stats --report cuda_gpu_kern_sum --format csv "$method.nsys-rep"
done
```

The timed graph cases use a fused grid and nine shuffled rounds of 32 calls per capture. The profile separates the two kernels to measure the cost of Tensor Core scatter directly. It reports kernel durations and provides no L2 or DRAM counters. For value checks, the benchmark compares up to 8,192 sampled outputs per case to FP64, and compares every output bitwise across formats both directly and after changing the input in place and replaying the graph. The CUDA check also covers row and key groups, transposed key accumulators, partial boundary tiles, pitched inputs and separate launches.
