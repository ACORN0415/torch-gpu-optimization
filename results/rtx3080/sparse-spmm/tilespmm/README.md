# Native TileSpMM comparison on RTX 3080

[한국어](README.ko.md)

TileSpMM uses variable row tile sizes on Tensor Cores. This comparison builds the authors' FP16 CUDA kernel for SM86 and retains their tile selection and tuning. The adapter adds a CUDA Graph that clears the output before launching the original workers on their original streams. The reset and all populated worker streams are included in every replay. The original standalone timing loop repeatedly accumulates into the same output, so its timings are excluded from the comparison. [TileSpMM paper](https://doi.org/10.1145/3832810.3832918) · [Pinned implementation](https://github.com/SuperScientificSoftwareLaboratory/TileSpMM/tree/1985f7a89ba2b08b6ab5c10754be1ea7576743d7)

Both implementations use canonical CSR order, glibc `srand(1325)` operands from the pinned implementation, FP16 input, FP32 accumulation and a fresh FP32 product. The benchmark exports the exact matrix structure as general Matrix Market for the native program. It checks the shape and nonzero count and requires the native binary to verify the last timed graph output against cuSPARSE. Triton checks the eager output against an independent CPU FP64 CSR product, then checks graph replay after changing the dense operand in place.

Native TileSpMM uses one CUDA-event average of 1,000 graph replays per process. Triton uses nine interleaved event batches of 50 graph replays per process. The cuSPARSE control uses the upstream C++ event timer on ordinary launches, so its column is a reference under a different dispatch mode. All measured replay times exclude setup and repacking. The three processes repeat the same operand seed to match upstream behavior.

RTX 3080, driver 610.88, CUDA 12.6.85, PyTorch 2.14.1+cu126, Triton 3.8.0, benchmark source `3426d99`, `b8399c2`.

## Results

Medians in µs. TileSpMM and Triton use CUDA Graphs. The cuSPARSE column uses ordinary CUDA dispatch.

| CSR fixture | Dense width | TileSpMM | Triton compact map | Triton prepared | Triton CSR | cuSPARSE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| bcsstk17 | 64 | 18.68 | **17.39** | 17.45 | 43.58 | 71.09 |
| ca-GrQc | 64 | 26.82 | **25.48** | 25.62 | 26.19 | 41.36 |
| p2p-Gnutella31 | 32 | 45.93 | 40.49 | 41.02 | **38.81** | 55.08 |

The fastest measured Triton path led TileSpMM on all three fixtures in this replay comparison. On p2p-Gnutella31, the 64-column Triton tile originally took 55.07 µs versus 45.92 µs for TileSpMM in that sweep. The retest uses a 32-column Triton tile to match the logical width, lowering the Triton CSR median to 38.81 µs. Its plan uses no Tensor Core windows on this mask. The original width-64-tile runs remain in the artifact.

Nsight verifies a reset on every native replay. On p2p-Gnutella31, the native reset and kernel medians were 12.26 and 31.49 µs, respectively. Triton used one kernel with a median of 41.75 µs, down from 60.72 µs with the 64-column tile in a separate capture. On bcsstk17 the native kernel families can run concurrently after the reset, so their individual durations should not be added to estimate product latency.

[bcsstk17](https://sparse.tamu.edu/HB/bcsstk17) · [ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html) · [p2p-Gnutella31](https://snap.stanford.edu/data/p2p-Gnutella31.html) · [Nsight](profile/)

## Reproduce

The complete-product graph helper is applied to a separate working copy of the pinned native repository. The published benchmark does not redistribute third-party kernel code.

```sh
git clone https://github.com/SuperScientificSoftwareLaboratory/TileSpMM.git /tmp/tilespmm
git -C /tmp/tilespmm checkout 1985f7a89ba2b08b6ab5c10754be1ea7576743d7
python src/torch_gpu_optimization/sparse/spmm/native/configure_tilespmm_benchmark.py /tmp/tilespmm
make -C /tmp/tilespmm -f pre/prepare.mk PREPARE_FROM_SCRIPT=1 DEVICE=0 CUDA_ARCH=86
make -C /tmp/tilespmm fp16 CUDA_ARCH=86
OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_tilespmm_compare_bench \
  --native /tmp/tilespmm/bin/tilespmm_fp16 --matrix /path/to/bcsstk17.tar.gz \
  --width 64 --phase 1 --out /tmp/bcsstk17-w64-1
```

Use phases 1–3 and widths 64 for bcsstk17 and ca-GrQc, and 32 for p2p-Gnutella31. The CSVs also include plan timing, whose scope differs across implementations. Run Nsight Systems with `--trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop` and pass `--profile native`, `--profile triton-compact`, or `--profile triton-prepared` to the benchmark.
