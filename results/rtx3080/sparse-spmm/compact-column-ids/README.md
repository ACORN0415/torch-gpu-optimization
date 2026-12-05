# Compact unsigned column IDs in CSR SpMM

[한국어](README.ko.md)

CSR, packed-row CSR and hybrid SpMM now accept int32, uint8 and uint16 column IDs on the GPU. `tune_csr_spmm(..., compact_indices=True)` validates CPU int32 CSR, chooses a type from the highest used column ID, and transfers one encoded column array shared by all candidates. The bounds are 255 for uint8 and 65,535 for uint16. Larger IDs retain int32. CPU planning, row offsets, Tensor Core neighbor IDs and row maps continue to use their prior representations.

The benchmark compares column dtypes with a fixed matrix, candidate, operands, output buffer, and graph timing method. Synthetic integer FP16 values and dense inputs follow the native TileSpMM fixture seed. CPU FP64 reference comparisons cover every run and changed-input graph replay. A separate GPU test checks uint8 and uint16 limits, the unsigned sign boundary, int32 fallback, and segmented CSR.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, source `e79b7d5`. Three processes per case contributed nine paired batches of 50 graph replays for each dtype. Byte counts refer to the stored CSR column array.

## Results

| Matrix | Width | CSR column bytes, Int32 → UInt16 | Graph µs, Int32 → UInt16 |
| --- | ---: | ---: | ---: |
| bcsstk17 | 64 | 1,714,600 → 857,300 | 17.86 → 17.69 |
| ca-GrQc | 64 | 115,920 → 57,960 | 16.79 → 16.45 |
| p2p-Gnutella31 | 32 | 591,568 → 295,784 | 25.42 → 25.27 |
| wiki-Vote | 32 | 414,756 → 207,378 | 16.81 → 16.75 |

All four matrices used UInt16 and halved the GPU storage for the CSR column array. The pooled medians moved by 0.4–2.1%, and every fixture also had a process where Int32 was faster. Compact encoding remains opt-in. UInt8 was exercised by the synthetic correctness test.

Nsight Systems recorded one kernel per replay for both encodings, with 32 calls per trace. The median was 16.48 → 16.56 µs on bcsstk17 and 24.50 → 24.02 µs on p2p-Gnutella31. These traces record kernel duration. [Profiles](profile/)

## Reproduce

```bash
python -c 'from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_compact_bench import check_compact_spmm; check_compact_spmm()'
for phase in 1 2 3; do
  for spec in 'bcsstk17.tar.gz 64 hybrid-packed-8' 'ca-GrQc.txt.gz 64 packed-4' 'p2p-Gnutella31.txt.gz 32 packed-16' 'wiki-Vote.txt.gz 32 csr-w1'; do
    read -r matrix width method <<< "$spec"
    OMP_NUM_THREADS=2 python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_compact_bench --matrix "/path/to/matrices/$matrix" \
      --width "$width" --method "$method" --phase "$phase" --out "${matrix%%.*}-w$width-$phase"
  done
done
```

For a matched Nsight Systems capture, add `--profile int32` or `--profile compact` and use `--trace=cuda --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop`.

[GPU correctness checks](correctness.txt)
