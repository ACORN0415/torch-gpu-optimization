# Compact and deterministic edge-grid CSR SpMM

[한국어](README.ko.md)

[Optional empty-row bitmap compression](empty-bitmap/README.md)

[Lower-memory CPU planning from CSR boundaries](boundary-planner/README.md)

[Skip redundant split-row loads](split-edge-mask/README.md)

[CTA omission experiment for chunks containing only split rows](chunk-pruning/README.md)

[Multiple output features per CTA](feature-tiles/README.md)

[Pitched dense inputs at width three](input-pitch/README.md)

`edge_grid_csr_spmm` is an opt-in path for fixed CSR offsets and one to four output features. Each nonzero stores a single byte giving its row's ordinal within that CTA's edge chunk. The plan maps local ordinals to global rows and records which rows cross chunk boundaries. The kernel stores complete rows directly, assigns crossing rows to dedicated CTAs and fills empty rows in that same launch. Each output address has one writer. The benchmark also measures a compact atomic variant to separate row-index compression from the change in accumulation.

```python
from torch_gpu_optimization.sparse.spmm.sparse_spmm_edge_grid import (
    edge_grid_csr_spmm,
    make_edge_grid_spmm_rows,
)

plan = make_edge_grid_spmm_rows(cpu_offsets, block=128).to(dense.device)
out = edge_grid_csr_spmm(offsets, columns, values, dense, plan)
```

Prepare the plan from the same offsets as the CUDA CSR input. Rebuild it when offsets change. With fixed buffers, columns, values and dense features can change between CUDA Graph replays. CSR indices and values are contiguous. Dense features are consecutive within each row, and rows may have padding. Values and dense features accept FP16, BF16 or FP32, and output is FP32. The caller can supply a contiguous non-aliasing output buffer.

### RTX 3080 results

The two chunk sizes were measured on matching resident input and output buffers, with three seeds and nine shuffled paired rounds per condition. Entries below illustrate the fastest ordered setting and the fastest of Natural CSR and two cuSPARSE controls for selected groups. Timing is CUDA Graph replay per call.

| BF16, width 1 | CSR or cuSPARSE (µs) | Ordered (µs) | Ordered plan bytes |
| --- | ---: | ---: | ---: |
| Wiki-Vote | 7.42 | 3.95 | 141,541 |
| ca-AstroPh | 14.48 | 12.19 | 947,248 |
| ca-GrQc | 6.11 | 2.54 | 136,204 |
| email-Eu-core | 5.29 | 2.48 | 31,907 |
| p2p-Gnutella08 | 3.25 | 2.32 | 47,777 |
| bcsstk17 | 5.73 | 9.04 | 492,078 |
| Uniform 95% sparse | 8.37 | 17.50 | 895,296 |

The ordered path beat the best checked reference in all three seeds in 22 of 30 fixture, dtype and width groups. ca-AstroPh width 4 favored the references. Wiki-Vote's ordered plan at chunk size 256 used 141,541 bytes versus 414,756 bytes for expanded COO row IDs, a 65.9% reduction. The compact atomic plan at chunk size 128 used 134,453 bytes there. Ordered metadata includes IDs for empty and split rows, so its plan can exceed the original row-ID array on inputs with many empty rows, including ca-GrQc.

Nsight Systems traced 32 calls per Wiki-Vote width-1 route. The original scan and compact atomic route each used a zero fill followed by an 811-CTA compute kernel. The ordered256 route ran one 783-CTA kernel. The profile records kernel durations independently of Graph latency above. Benchmarking and profiling held the shared RTX 3080 lock, with no CUDA compute processes at startup. WSL reported 27% utilization at startup.

All 90 fixture, dtype, width and seed combinations passed FP64 reference and changed-input Graph replay checks. The ordered path's maximum absolute error was `4.25e-7`. Its repeated eager outputs matched bitwise. The boundary check also exercises all-empty masks, single long rows, exact chunk boundaries, all 256 ordinal values, large row gaps, and captured output allocation with changes to columns, sparse values and dense features.

### Reproduce

Use the [benchmark environment and archives](../README.md#reproduce). Set `MATRICES` to the archive directory.

```sh
bench=results/rtx3080/sparse-spmm/skinny-coo-grid
scratch=$(mktemp -d)
export PYTHONPATH="$PWD/src"
flock -w 60 /tmp/rtx3080-research.lock bash -ceu '
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)"
  python "$1/check_compact.py"
  python "$1/bench.py" --compare-compact --seeds 131 173 211 --fixtures uniform-95 \
    "$2/wiki-Vote.txt.gz" "$2/bcsstk17.tar.gz" "$2/ca-AstroPh.txt.gz" "$2/ca-GrQc.txt.gz" \
    "$2/email-Eu-core.txt.gz" "$2/p2p-Gnutella08.txt.gz" --out "$3/bf16.csv"
  python "$1/bench.py" --compare-compact --dtype fp16 --seeds 313 367 401 \
    --fixtures "$2/ca-AstroPh.txt.gz" "$2/ca-GrQc.txt.gz" "$2/email-Eu-core.txt.gz" --out "$3/fp16.csv"
' bash "$bench" "$MATRICES" "$scratch"
python "$bench/compact-ordered/summarize.py" --out "$scratch/summary.csv" "$scratch/bf16.csv" "$scratch/fp16.csv"
```

For Nsight Systems, use the CUDA profiler API capture and CUDA Graph node tracing with one fixture, one width, one seed and `--profile ordered256`, `compact128` or `scan128`.

[Summary](summary.csv) · [BF16 timing rounds](bf16.csv) · [FP16 timing rounds](fp16.csv) · [Nsight kernels](nsys-kernels.csv) · [Correctness](check.txt) · [GPU telemetry](telemetry.csv)
