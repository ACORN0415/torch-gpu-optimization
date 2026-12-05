# Exact-width natural CSR tiles on RTX 3080

[한국어](README.ko.md) · [Eight-column tile study](../README.md)

`natural_csr_spmm` now uses the next power of two of the output width for the narrow-tile path. For widths 1–4 this replaces the previous eight-column tile with 1, 2, 4 and 4 columns respectively. Four adjacent CSR rows per CTA, eight entries per reduction step, two warps and FP32 accumulation remain the same. The existing matching-FP16/BF16 SM86 guard stays in place. Widths 5–8 keep the same tile and warp selection. The path uses the original sparse inputs and writes directly to the output without extra workspace.

## RTX 3080 results

Five matrices, two input dtypes and two new seeds produced 160 paired conditions. The 80 conditions with widths 1–4 enter the new path. The 80 conditions with widths 5–8 are controls. Both fixed-address timings use the same launch helper and preallocated buffers. They compare the eight-column tile with the width-rounded tile at equal warp counts. A separate measurement exercises the public API itself.

| Graph comparison at widths 1–4 | Faster than eight columns | Paired median latency reduction |
|---|---:|---:|
| Public `natural_csr_spmm` | 80/80 | 40.17% |
| Matched fixed-address launch | 80/80 | 40.27% |

The fixed-address result ranges from a 29.15% reduction in the smallest winning pair to median reductions of 47.48%, 42.00%, 32.53% and 32.29% by increasing width. Its Eager wall median reduction was 0.79%, with 57 of 80 wins. The public launcher includes tensor validation and is therefore reported separately from the prebound Eager comparison. Widths 5–8 have effectively the same Graph median. A separate exact GPU test covered 99 width, index-type and value-type combinations and changed the CSR data in place during graph replay. All 160 benchmark conditions passed FP64 output and changed-input replay checks. The maximum recorded absolute error across methods was 1.43e−5.

Nsight Systems captured 32 BF16 Graph launches per method. The output grid and 64 threads per block stayed the same.

| Matrix and width | Eight-column kernel | Width-rounded kernel |
|---|---:|---:|
| p2p-Gnutella08, 1 | 6.129 µs | 3.776 µs |
| bcsstk17, 2 | 16.592 µs | 7.377 µs |
| wiki-Vote, 4 | 35.697 µs | 21.185 µs |

[Paired CSV](exact-production.csv) · [Manifest](exact-production.json) · [Correctness](correctness.txt) · [Nsight](profile/)

## Reproduce

Use the [natural CSR source environment](../../README.md#reproduce) with `matrices` pointing to the compressed graph fixtures. Checksums are recorded in the manifest.

```bash
module=torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_natural_bench
python -m torch_gpu_optimization.sparse.spmm.checks.sparse_spmm_natural_check
python -m "$module" --matrices "$matrices/p2p-Gnutella08.txt.gz" "$matrices/ca-GrQc.txt.gz" \
  "$matrices/email-Eu-core.txt.gz" "$matrices/bcsstk17.tar.gz" "$matrices/wiki-Vote.txt.gz" \
  --widths 1 2 3 4 5 6 7 8 --seeds 173 277 --compare-exact-width --calls 48 --order-seed 4201 \
  --out exact-production.csv
```

For Nsight Systems, pass `--matrices FILE --widths N --dtypes bf16 --seeds 173 --profile natural` with CUDA profiler API capture and CUDA Graph node tracing. Use `natural-eight-cols` for the prior geometry.
