# SpMM with natural CSR row groups on RTX 3080

[한국어](README.ko.md)

`natural_csr_spmm` assigns four adjacent CSR rows to each CTA. The kernel reads their degrees from the supplied offsets, fills all-empty row groups directly, and processes short rows together. For groups with longer rows, it uses parallel masked reductions at output widths of 16 or less and the existing per-row CSR loop at wider widths. Each tile writes its output once. The path uses the original CSR index and value buffers directly. It adds no GPU row permutation, plan upload, or intermediate buffer, and follows valid in-place CSR structure changes when replaying a CUDA Graph. The method is opt-in. The motivation is consistent with the direct-CSR first-use regime described in RA-SpMM. [RA-SpMM](https://doi.org/10.1016/j.future.2026.108859)

```python
from torch_gpu_optimization.sparse.spmm.sparse_spmm_packed import natural_csr_spmm

result = natural_csr_spmm(offsets, columns, values, dense, out=output)
```

[Follow-up SM86 narrow tiles](narrow-tiles/README.md) tune widths 1–8 on the same natural path.

## Measurements

The main and repeat suites compare the same int32 CSR structure, matching FP16 or BF16 input values, and a common preallocated FP32 output. The sparsity pattern comes from each named fixture. Values and dense operands are generated from the recorded seeds. The CSR controls use one or two warps per tile and no plan. The packed control builds and uploads the existing row permutation. The cuSPARSE controls are ALG2 and ALG3 with `SpMM_preprocess`. Each launch and changed-input Graph replay is checked against an FP64 product. The separate correctness test also mutates offsets and column indices, tests pitches, and includes unsigned compact indices.

`graph-gpu` measures warmed Graph replay and `eager-wall` includes the actual benchmark host wrappers. The direct Triton controls prebind their launches while the public natural and packed functions also validate arguments on each eager call. `setup_us` measures prepared-path setup after input upload, excluding kernel compilation and the common reference and output allocation. Zero for the natural and direct paths indicates that they require no sparse-structure preparation. Workspace bytes count explicit device metadata or cuSPARSE workspace, with allocator deltas for the warmed call reported separately.

The main suite covered 100 matrix, width, dtype and seed conditions. The repeat used 64 conditions with different seeds and included two additional matrices. The maximum absolute error across all recorded runs and replays was **2.04e−5**. Warmed calls allocated zero additional PyTorch bytes in the measured harness.

| Suite, widths 8 and 16 | vs faster direct CSR | vs prepared packed | vs faster cuSPARSE |
|---|---:|---:|---:|
| Main, 40 conditions | 28 wins, 30.08% lower median paired latency | 8 wins, 60.65% higher | 20 wins, 17.53% higher |
| Repeat, 32 conditions | 24 wins, 30.40% lower median paired latency | 12 wins, 37.40% higher | 16 wins, 5.25% higher |

At width 16, the pooled Graph median on p2p-Gnutella31 was **22.62 µs** compared with **46.00 µs** for the faster direct CSR control, **25.40 µs** for packed and **25.10 µs** for the faster cuSPARSE control. The repeat measured **22.61, 46.12, 25.34 and 24.85 µs** respectively. Packed required 250,344 bytes of row metadata and prepared ALG3 required 500,708 bytes of workspace for that fixture. On bcsstk17 at width 16 the corresponding main-suite medians were **8.38, 14.51, 16.97 and 16.98 µs**. On wiki-Vote at width 8 this path took **40.92 µs** and the best direct control took **17.73 µs**. Prepared and cuSPARSE paths perform better in many reused workloads, especially at wider feature widths. The no-plan path is useful at favorable widths or when structure preparation cannot be reused.

Nsight Systems captured one kernel per call on both BF16 width-16 fixtures. Across 32 captured calls, p2p-Gnutella31 ran in **26.515 µs** versus **54.115 µs** for the one-warp direct control and **28.977 µs** for prepared cuSPARSE ALG3. On bcsstk17 the respective medians were **9.793, 16.640 and 19.584 µs**. In synchronized Eager timing, a prebound direct CSR control was faster in all 40 narrow cases of the main run.

[Main CSV](production.csv) · [Repeat CSV](repeat.csv) · [Correctness](correctness.txt) · [Nsight kernel summaries](profile/)

## Reproduce

Run from the repository root with the [source environment](../../../../README.md#repository-layout). Set `matrices` to a directory with the original compressed SuiteSparse and SNAP inputs. Their checksums are recorded in the manifests.

```bash
module=torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_natural_bench
python -m torch_gpu_optimization.sparse.spmm.checks.sparse_spmm_natural_check
python -m "$module" --matrices "$matrices/ca-GrQc.txt.gz" "$matrices/ca-HepTh.txt.gz" \
  "$matrices/p2p-Gnutella31.txt.gz" "$matrices/wiki-Vote.txt.gz" "$matrices/bcsstk17.tar.gz" \
  --widths 8 16 32 67 128 --seeds 29 53 --out production.csv
python -m "$module" --matrices "$matrices/p2p-Gnutella31.txt.gz" "$matrices/ca-HepTh.txt.gz" \
  "$matrices/cage12.tar.gz" "$matrices/email-Eu-core.txt.gz" --widths 8 16 19 79 \
  --seeds 79 101 --calls 48 --order-seed 338 --out repeat.csv
```

For Nsight Systems, pass `--matrices FILE --widths 16 --dtypes bf16 --seeds 29 --profile METHOD` under CUDA profiler API capture and CUDA Graph node tracing. The measured matrix files were `p2p-Gnutella31.txt.gz` and `bcsstk17.tar.gz`.
