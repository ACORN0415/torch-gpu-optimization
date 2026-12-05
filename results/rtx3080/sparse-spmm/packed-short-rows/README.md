# Packed short rows for CSR SpMM on RTX 3080

[한국어](README.ko.md)

The CPU plan partitions one canonical CSR into short, longer, and empty rows. One Triton launch assigns a group of short rows to a program, loads their CSR entries with independent row bounds, and reduces their FP32 products across the entry axis. Longer rows use the existing streaming row kernel and empty rows use the existing zero store. These paths write disjoint rows. The plan stores one int32 row ID per row, plus host-side counts, and execution uses no partial-output workspace.

This experiment applies row-length partitioning to a SIMT CSR path. Compare the related use of row structure in the hybrid Tensor Core/CUDA design of RSH-SpMM. [RSH-SpMM paper](https://arxiv.org/abs/2603.08734)

The comparison uses the same FP16 input values, FP32 accumulation, and output contract as the [native TileSpMM benchmark](../tilespmm/). The one-warp packed control uses the same kernel with all nonempty rows on the regular path. The packed configurations trade off a bounded short-row degree, rows per CTA, and warp count. For example, `triton-pack16-r2` packs two rows of at most 16 entries with one warp, and `triton-pack4-r8` packs eight rows of at most four entries with two warps. All methods use the same 32- or 64-column tile for a given fixture. bcsstk17 was kept out of the configuration screening.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, source `f0a4d76`. Three processes use the fixed operand seed from TileSpMM. Triton measures nine interleaved CUDA Graph or synchronized eager batches of 50 calls. TileSpMM measures 1,000 graph replays per process, including output reset. Native cuSPARSE is recorded as an ordinary-dispatch control. All setup and CPU planning are outside the replay results.

## Results

Pooled Triton medians and medians of native process averages, in µs for CUDA Graph replay. The packed column selects among six configurations. Its label lists the short-row degree cutoff, number of packed rows and warp count.

| Matrix and width | Old CSR | One-warp control | Packed CSR | Best existing hybrid | TileSpMM |
| --- | ---: | ---: | ---: | ---: | ---: |
| p2p-Gnutella31, 32 | 41.16 | 37.27 | **25.64 (16×4, 1 warp)** | 41.14 | 45.98 |
| ca-GrQc, 64 | 24.78 | 22.02 | **16.36 (4×8, 2 warps)** | 24.06 | 25.70 |
| bcsstk17, 64 | 43.03 | 44.09 | 30.11 (4×8, 2 warps) | **17.31** | 17.57 |
| wiki-Vote, 32 | 16.34 | 16.34 | 15.99 (4×8, 1 warp) | 16.40 | **15.28** |

The packed path lowered latency against the old CSR kernel by 37.7% at p2p-Gnutella31 and 34.0% at ca-GrQc. The same packed configuration led all tested methods in each of the three processes for its respective fixture. The existing Tensor Core hybrid still led on bcsstk17, and TileSpMM led on wiki-Vote. Packed SpMM remains opt-in.

In 32 Graph replays, Nsight measured 24.55 µs for the p2p-Gnutella31 packed kernel versus 37.46 µs for the one-warp control. Packing decreased CTAs from 19,275 to 7,152. At ca-GrQc the packed and old CSR kernel medians were 15.39 and 25.38 µs. Their grids used 3,416 and 6,552 CTAs respectively. Each capture had one kernel per call.

All native runs passed their final-output cuSPARSE comparison. Every Triton configuration matched the CPU FP64-based integer reference exactly, including replay after changing the dense input. The focused checks also cover FP16/BF16/FP32, odd output width, pitched values, empty rows and rejecting truncated CSR arrays before launch.

[Nsight kernel summaries and launch resources](profile/)

## Reproduce

Build the [native TileSpMM adapter](../tilespmm/README.md#reproduce). Set the native binary and matrix locations to match your checkout.

```bash
python -c 'from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_tilespmm_compare_bench import check_packed_spmm; check_packed_spmm()'
for phase in 1 2 3; do
  for spec in 'bcsstk17.tar.gz 64' 'ca-GrQc.txt.gz 64' 'p2p-Gnutella31.txt.gz 32' 'wiki-Vote.txt.gz 32'; do
    read -r matrix width <<< "$spec"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_tilespmm_compare_bench --packed-sweep \
      --native /tmp/tilespmm/bin/tilespmm_fp16 --matrix "/path/to/matrices/$matrix" \
      --width "$width" --phase "$phase" --out "${matrix%%.*}-w$width-$phase"
  done
done
```

For Nsight Systems, add `--profile triton-pack16-r2` to the benchmark and run it with `--trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop`.

[Focused CUDA correctness checks](correctness.txt)

[Pack short residual rows alongside Tensor Core windows](hybrid-residual/)
