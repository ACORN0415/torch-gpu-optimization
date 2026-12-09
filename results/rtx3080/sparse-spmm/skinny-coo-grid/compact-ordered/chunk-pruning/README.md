# Omit chunks that contain only split rows

[한국어](README.ko.md)

The prototype omits ordinary edge CTAs whose rows all cross chunk boundaries. The already-validated split-row mask identifies these chunks using an empty ordinal range. Retained chunk records store the original chunk ID, row-map base and ordinal range. The dedicated split-row CTA schedule and the original accumulation order stay identical. A compact map is used when at least one chunk is omitted.

The RTX 3080 comparison pairs this prototype with split-edge masking that still launches all ordinary edge CTAs. Both sides use the same CSR, values, dense features, output, empty-row encoding and 128- or 256-entry chunks. BF16 and FP16 feature widths were 1, 2 and 4, with three seeds and nine shuffled matched rounds per condition.

| BF16 width 1, 128-edge chunks | Original → retained edge CTAs | CUDA Graph replay |
| --- | ---: | ---: |
| Uniform 95% sparse | 6,560 → 0 | 23.02 → 9.60 µs |
| Wiki-Vote | 811 → 608 | 3.82 → 3.78 µs |
| ca-AstroPh | 3,095 → 2,836 | 16.19 → 16.26 µs |
| email-Eu-core | 200 → 160 | 2.38 → 2.53 µs |

The median reduction over 66 main groups was 0.00%. Of the 48 groups where any CTAs were omitted, 21 improved and the median change was a 0.71% slowdown. In the additional same-process control, the pruned uniform width-1 result was 9.58 µs versus 8.40 µs for Natural CSR. Wiki-Vote width 1 still favored the unpruned 256-edge setup (3.36 µs) over the pruned 128-edge setup (3.74 µs). The production API remains at the existing split-row masking option.

Nsight Systems traced 32 launches per version. On the uniform width-1 input, total CTAs including dedicated split rows fell from 10,656 to 4,096 and median kernel duration fell from 24.30 to 10.43 µs. On Wiki-Vote, reducing the grid from 1,516 to 1,313 CTAs left median kernel duration at 4.48 µs. Both routes launched one kernel per call.

Matched outputs agreed bitwise. All 117 benchmark and control conditions passed the FP64 and changed-input Graph checks. The GPU boundary suite covered 216 cases. A separate CPU check verified retained chunk IDs and payloads for 90 generated masks. The calculations ran under the shared RTX 3080 lock after checking the CUDA compute-process list.

## Reproduce

Use a disposable worktree at `bf1a25c`. Set `REPORT` to the absolute path to this report directory and `MATRICES` to the matrix archive directory. Use the [parent benchmark environment](../../README.md#reproduce).

```sh
bench=results/rtx3080/sparse-spmm/skinny-coo-grid
scratch=$(mktemp -d)
git apply --unidiff-zero "$REPORT/prototype.patch"
export PYTHONPATH="$PWD/src"
flock -w 60 /tmp/rtx3080-research.lock bash -ceu '
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)"
  python "$1/check_compact.py"
  python "$1/bench_empty_bitmap.py" --compare prune-chunks --seeds 809 853 907 --fixtures uniform-95 \
    "$2/wiki-Vote.txt.gz" "$2/ca-GrQc.txt.gz" "$2/ca-AstroPh.txt.gz" "$2/p2p-Gnutella08.txt.gz" \
    "$2/email-Eu-core.txt.gz" "$2/bcsstk17.tar.gz" --out "$3/bf16.csv"
  python "$1/bench_empty_bitmap.py" --compare prune-chunks --dtype fp16 --seeds 919 953 991 --fixtures uniform-95 \
    "$2/wiki-Vote.txt.gz" "$2/bcsstk17.tar.gz" "$2/ca-AstroPh.txt.gz" --out "$3/fp16.csv"
  python "$1/bench_empty_bitmap.py" --compare prune-chunks --natural-control --fixtures uniform-95 \
    "$2/wiki-Vote.txt.gz" --seeds 1009 1033 1061 --out "$3/control.csv"
' bash "$bench" "$MATRICES" "$scratch"
python "$REPORT/summarize.py" --out "$scratch/summary.csv" "$scratch/bf16.csv" "$scratch/fp16.csv"
```

For Nsight Systems, use `--compare prune-chunks --profile retain128` or `--compare prune-chunks --profile prune128` with one fixture, width and seed and enable CUDA profiler API capture and CUDA Graph node tracing.

[Summary](summary.csv) · [BF16 raw rounds](bf16.csv) · [FP16 raw rounds](fp16.csv) · [Natural CSR control](control.csv) · [Nsight kernels](nsys-kernels.csv) · [Correctness](check.txt) · [GPU telemetry](telemetry.csv)
