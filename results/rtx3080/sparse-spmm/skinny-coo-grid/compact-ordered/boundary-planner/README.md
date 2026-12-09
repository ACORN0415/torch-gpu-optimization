# Build edge-grid plans from CSR boundaries

[한국어](README.ko.md)

The CPU planner constructs runs from the start of each nonempty CSR row and chunks that cut through a row. It merges those boundary positions and expands only the final byte-sized local ordinals to one value per nonzero. When every nonempty row has one entry, the ordinal sequence repeats directly for each chunk. The resulting row plans match the previous planner byte for byte. The public API, resident storage and GPU kernel are unchanged.

This comparison runs the previous planner from `85cc799` and the new implementation in one process on an AMD Ryzen 5 5600. It alternates call order over 21 matched rounds. The nine masks include four generated distributions and five real matrices. Each mask uses both chunk sizes and both settings for empty-row compression. Peak bytes are from `tracemalloc` during a separate planner call and include the returned plan. They are distinct from process RSS and GPU memory.

Across all 36 groups, the median paired latency reduction was 27.9% and the median traced peak reduction was 78.5%. The median latency improved in every group. Selected measurements below use 256-entry chunks with empty-row compression enabled.

| Input | Previous → new CPU preparation | Previous → new traced peak |
| --- | ---: | ---: |
| One long row, 1,048,576 entries | 7,343 → 348 µs | 17.91 → 1.31 MB |
| Uniform degree 205, 839,680 entries | 8,829 → 484 µs | 14.36 → 1.20 MB |
| Single-entry rows | 711 → 310 µs | 2.90 → 2.10 MB |
| Uniform degrees 1–4 | 1,549 → 1,264 µs | 6.12 → 5.37 MB |
| Wiki-Vote | 413 → 324 µs | 1.81 → 0.37 MB |
| ca-AstroPh | 1,764 → 1,258 µs | 7.30 → 2.04 MB |
| bcsstk17 | 950 → 480 µs | 7.37 → 0.95 MB |

All 168 generated cases and all measured fixture plans matched the original counts, tensor shapes, dtypes and elements. The RTX 3080 checks covered 72 layouts and changed-input CUDA Graph replay. A further 12 FP16 cases on Wiki-Vote and ca-AstroPh passed the matched list/bitmap, FP64 and replay checks.

## Reproduce

Set `MATRICES` to the directory of input archives listed in the [fixture hashes](../../fixtures.sha256). This timing run used Python 3.10, PyTorch 2.14.1+cu126 and NumPy in the same environment as the parent experiment.

```sh
bench=results/rtx3080/sparse-spmm/skinny-coo-grid
report=$bench/compact-ordered/boundary-planner
scratch=$(mktemp -d)
git show 85cc799:src/torch_gpu_optimization/sparse/spmm/sparse_spmm_edge_grid.py > "$scratch/baseline.py"
export PYTHONPATH="$PWD/src"
python "$report/bench.py" --baseline "$scratch/baseline.py" --out "$scratch/paired.csv" \
  --fixtures uniform-95 singletons short-uniform single-long "$MATRICES/wiki-Vote.txt.gz" \
  "$MATRICES/ca-GrQc.txt.gz" "$MATRICES/ca-AstroPh.txt.gz" "$MATRICES/bcsstk17.tar.gz" "$MATRICES/email-Eu-core.txt.gz"
flock -w 60 /tmp/rtx3080-research.lock bash -ceu '
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)"
  python "$1/check_compact.py"
  python "$1/bench_empty_bitmap.py" --fixtures "$2/wiki-Vote.txt.gz" "$2/ca-AstroPh.txt.gz" \
    --dtype fp16 --widths 1 3 4 --seeds 701 743 --out "$3/gpu-replay.csv"
' bash "$bench" "$MATRICES" "$scratch"
```

[CPU timing rounds](paired.csv) · [CPU equality check](cpu-check.txt) · [GPU regression check](gpu-check.txt) · [GPU replay cases](gpu-replay.csv) · [GPU telemetry](telemetry.csv)
