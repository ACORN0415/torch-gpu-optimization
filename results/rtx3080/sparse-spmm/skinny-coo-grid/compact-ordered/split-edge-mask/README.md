# Skip redundant split-row loads in ordered edge-grid SpMM

[한국어](README.ko.md)

`make_edge_grid_spmm_rows(..., skip_split_edges=True)` adds a packed ordinal range to each ordinary edge chunk when any rows cross the chunk boundaries. Those rows are already reduced by dedicated CTAs. The ordinary edge CTAs use the range to skip loads of their columns, sparse values and dense features before the scan. The dedicated row reduction and empty-row writes retain their existing work. Plans with no split rows keep the original format. The optional metadata occupies four extra bytes per edge chunk.

The RTX 3080 comparison holds the data, output, empty-row encoding and CTA geometry fixed and varies only the split-edge option. It covers widths 1, 2 and 4, chunk sizes 128 and 256, BF16 and FP16, three seeds and nine shuffled matched rounds. Across 66 fixture, dtype, width and chunk-size groups, the median paired Graph replay time reduction was 4.98%, with 63 improvements. The largest regression was 5.95% on FP16 email-Eu-core at width 2 and chunk size 128. These results support an explicit option.

| BF16, width 1, chunk 256 | Original Graph (µs) | Masked Graph (µs) | Duplicate CSR edges skipped per feature |
| --- | ---: | ---: | ---: |
| ca-AstroPh | 19.57 | 15.97 | 97,472 |
| Wiki-Vote | 3.76 | 3.34 | 44,469 |
| bcsstk17 | 12.67 | 12.30 | 72,535 |
| ca-GrQc | 2.61 | 2.54 | 1,704 |

The duplicate-edge column counts entries of rows split by at least one chunk boundary. A CPU comparison checked that the stored ranges exclude precisely those entries. A run using three fresh seeds improved all 12 groups on ca-AstroPh and Wiki-Vote, with a median reduction of 13.63%.

Nsight Systems recorded 32 launches per method on each profiled input. On ca-AstroPh width 1 and chunk size 256, both versions launched one kernel with 3,536 CTAs, 128 threads per CTA and 40 registers per thread. Shared memory per CTA fell from 2,048 to 1,024 bytes, and median kernel duration moved from 14.40 to 11.75 µs in the traces. Timings and profiling held the shared RTX 3080 lock and checked the CUDA compute-process list before launch.

Original and masked eager outputs matched bitwise in all measured cases and each passed the FP64 reference and changed-input Graph replay checks. Maximum absolute reference error was `5.26e-7`. The 144-case regression suite also checked deterministic repeats, exact chunk boundaries, single long rows, empty rows and large gaps in row IDs.

### Reproduce

Use the [benchmark environment and fixtures](../../README.md#reproduce). Set `MATRICES` to the directory containing the archives.

```sh
bench=results/rtx3080/sparse-spmm/skinny-coo-grid
scratch=$(mktemp -d)
export PYTHONPATH="$PWD/src"
flock -w 60 /tmp/rtx3080-research.lock bash -ceu '
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)"
  python "$1/check_compact.py"
  python "$1/bench_empty_bitmap.py" --compare split-edges --fixtures uniform-95 \
    "$2/wiki-Vote.txt.gz" "$2/ca-GrQc.txt.gz" "$2/ca-AstroPh.txt.gz" "$2/p2p-Gnutella08.txt.gz" \
    "$2/email-Eu-core.txt.gz" "$2/bcsstk17.tar.gz" --out "$3/bf16.csv"
  python "$1/bench_empty_bitmap.py" --compare split-edges --dtype fp16 --seeds 521 557 593 \
    --fixtures "$2/bcsstk17.tar.gz" "$2/ca-GrQc.txt.gz" "$2/ca-AstroPh.txt.gz" "$2/email-Eu-core.txt.gz" \
    --out "$3/fp16.csv"
  python "$1/bench_empty_bitmap.py" --compare split-edges --seeds 607 641 673 \
    --fixtures "$2/ca-AstroPh.txt.gz" "$2/wiki-Vote.txt.gz" --out "$3/repeat.csv"
' bash "$bench" "$MATRICES" "$scratch"
python "$bench/compact-ordered/split-edge-mask/summarize.py" --out "$scratch/summary.csv" "$scratch/bf16.csv" "$scratch/fp16.csv"
```

For profiling, use one fixture, width and seed with `--compare split-edges --profile keep256` or `--compare split-edges --profile skip256`, enabling CUDA profiler API capture and CUDA Graph node tracing in Nsight Systems.

[Matched results](summary.csv) · [BF16 timing rounds](bf16.csv) · [FP16 timing rounds](fp16.csv) · [Fresh-seed repeat](repeat.csv) · [Skipped CSR entries](coverage.csv) · [Nsight kernels](nsys-kernels.csv) · [Correctness](check.txt) · [GPU telemetry](telemetry.csv)
