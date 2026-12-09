# Bitmap initialization for empty CSR edge-grid rows

[한국어](README.ko.md)

Pass `compress_empty_rows=True` to `make_edge_grid_spmm_rows` to request compressed empty-row metadata. Each occupied 128- or 256-row tile stores its tile number and one bit per row. The planner uses the bitmap when it occupies fewer bytes than an explicit list of empty row IDs. The grid still writes zeros only to empty rows in its existing launch, and the edge and split-row calculations are unchanged. The default remains the explicit row list.

The RTX 3080 comparison replaces only the empty-row metadata in otherwise matching plans. It uses the same BF16 or FP16 values, feature widths 1, 2 and 4, two chunk sizes, three seeds and nine shuffled matched rounds. The full run covers 81 fixture, dtype, width and seed combinations. Positive savings denote lower time.

| BF16, width 1, chunk size 256 | Empty-row metadata, list → bitmap | Full plan, list → bitmap | CUDA Graph, list → bitmap |
| --- | ---: | ---: | ---: |
| ca-AstroPh | 458,032 → 18,756 B | 947,248 → 507,972 B | 17.95 → 17.69 µs |
| ca-GrQc | 83,820 → 3,708 B | 135,016 → 54,904 B | 2.58 → 2.54 µs |
| p2p-Gnutella08 | 15,344 → 900 B | 46,861 → 32,417 B | 2.45 → 2.38 µs |
| Wiki-Vote | 8,752 → 1,188 B | 141,541 → 133,977 B | 3.71 → 3.71 µs |

Across the 48 bitmap-enabled fixture, dtype, width and chunk-size groups, the median of the paired Graph time reductions was 0.52%. At Wiki-Vote width 1 and chunk size 128, Graph latency increased from 4.26 to 4.74 µs in the initial run. With three fresh seeds, the comparison was 4.61 to 4.34 µs and the initial slowdown did not recur. The option is intended for reducing plan size. Nsight Systems traced 32 calls per route on ca-AstroPh width 1 and chunk size 256. The list launched 3,463 CTAs and the bitmap launched 3,536, each with 128 threads per CTA, 40 registers per thread and 2,048 bytes of shared memory per CTA.

Both encodings agreed bitwise for matched eager outputs and passed FP64 reference and changed-input Graph checks. The 72-case boundary suite covers all-empty and mixed masks, sparse occupancy and partially populated final tiles. The experiment held the shared RTX 3080 lock and checked for CUDA compute processes before starting.

### Reproduce

Use the [parent benchmark environment](../../README.md#reproduce) and set `MATRICES` to the input archive directory.

```sh
bench=results/rtx3080/sparse-spmm/skinny-coo-grid
scratch=$(mktemp -d)
export PYTHONPATH="$PWD/src"
flock -w 60 /tmp/rtx3080-research.lock bash -ceu '
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)"
  python "$1/check_compact.py"
  python "$1/bench_empty_bitmap.py" --fixtures uniform-95 "$2/wiki-Vote.txt.gz" "$2/ca-GrQc.txt.gz" \
    "$2/ca-AstroPh.txt.gz" "$2/p2p-Gnutella08.txt.gz" "$2/email-Eu-core.txt.gz" --out "$3/bf16.csv"
  python "$1/bench_empty_bitmap.py" --fixtures "$2/ca-GrQc.txt.gz" "$2/email-Eu-core.txt.gz" \
    "$2/p2p-Gnutella08.txt.gz" --dtype fp16 --seeds 521 557 593 --out "$3/fp16.csv"
' bash "$bench" "$MATRICES" "$scratch"
python "$bench/compact-ordered/empty-bitmap/summarize.py" --out "$scratch/summary.csv" "$scratch/bf16.csv" "$scratch/fp16.csv"
```

[Matched results](summary.csv) · [BF16 timing rounds](bf16.csv) · [FP16 timing rounds](fp16.csv) · [Fresh-seed repeat](verification.csv) · [Nsight kernels](nsys-kernels.csv) · [Correctness](check.txt) · [GPU telemetry](telemetry.csv)
