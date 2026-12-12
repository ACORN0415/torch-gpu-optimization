# Pitched dense inputs for ordered edge-grid SpMM

[한국어](README.ko.md)

`edge_grid_csr_spmm` accepts dense views whose features are consecutive within each row and whose rows do not overlap. The kernel reads the supplied row stride directly. For a logical width of three, a view of the first three columns of a four-column backing tensor has a row stride of four. The plan and contiguous FP32 output retain their existing formats. Padding is neither used in the reductions nor initialized by this operation.

The RTX 3080 benchmark uses the same prepared CSR, values and output for all layouts. It compares a contiguous input, resident views with strides 4 and 8, and a preallocated stride-4 view copied from the contiguous input each call. All four use the multi-feature tile. The BF16 suite includes width 4, where pitch 4 has the same physical layout as the contiguous control. The FP16 runs hold out two additional masks and use fresh seeds.

| Width 3 case | Faster groups | Median matched Graph time reduction |
| --- | ---: | ---: |
| Resident stride 4 | 14/14 | 9.80% |
| Resident stride 8 | 14/14 | 7.49% |
| Copy into stride 4 each call | 5/14 | −14.76% |

At width 3 and 128-entry chunks, BF16 Graph medians moved from 11.36 to 8.19 µs on Wiki-Vote and 32.66 to 27.07 µs on ca-AstroPh for resident stride 4. FP16 ca-AstroPh moved from 32.24 to 26.54 µs. The separate width-3 control compared the padded multi-feature path against the contiguous one-feature path in the same process. Padding won five of the six fixture and chunk-size medians. Wiki-Vote with 256-entry chunks still favored one feature per CTA (8.11 µs versus 8.91 µs).

Resident stride 4 increases the dense backing size by one third at width 3. The copy path keeps both buffers and adds a kernel at each call. In the ca-AstroPh profile, the contiguous and stride-4 SpMM kernels both launched 6,981 CTAs. Median kernel duration fell from 33.67 to 27.97 µs, while the copy mode added a 3.81 µs median copy kernel. GPU executions used the shared lock and checked for CUDA compute processes at launch.

All 84 benchmark and control cases passed FP64 comparison and changed-input Graph replay. Each replay agreed bitwise with its matching eager path. The 288-case boundary suite plus the shifted pitched input check covered deterministic repeats, a nonzero storage offset, NaN-filled padding, in-place input updates and rejection of overlapping rows.

## Reproduce

Set `MATRICES` to the archive directory. Use the [parent benchmark environment](../../README.md#reproduce).

```sh
bench=results/rtx3080/sparse-spmm/skinny-coo-grid
report=$bench/compact-ordered/input-pitch
scratch=$(mktemp -d)
export PYTHONPATH="$PWD/src"
flock -w 60 /tmp/rtx3080-research.lock bash -ceu '
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)"
  python "$1/check_compact.py"
  python "$2/bench.py" --matrices "$3/wiki-Vote.txt.gz" "$3/ca-AstroPh.txt.gz" \
    "$3/ca-GrQc.txt.gz" "$3/bcsstk17.tar.gz" --out "$4/bf16.csv"
  python "$2/bench.py" --dtype fp16 --widths 3 --seeds 1481 1511 1531 --matrices \
    "$3/email-Eu-core.txt.gz" "$3/p2p-Gnutella08.txt.gz" "$3/ca-AstroPh.txt.gz" --out "$4/fp16.csv"
  python "$2/bench.py" --tile1-control --widths 3 --seeds 1543 1571 1601 --matrices \
    "$3/wiki-Vote.txt.gz" "$3/ca-AstroPh.txt.gz" "$3/bcsstk17.tar.gz" --out "$4/control.csv"
' bash "$bench" "$report" "$MATRICES" "$scratch"
python "$report/summarize.py" --out "$scratch/summary.csv" "$scratch/bf16.csv" "$scratch/fp16.csv"
```

For Nsight Systems, choose ca-AstroPh with `--blocks 128 --widths 3 --seeds 1409` and one of `--profile contiguous`, `--profile pitch4` or `--profile copy4`. Enable CUDA profiler API capture and CUDA Graph node tracing.

[Matched summary](summary.csv) · [BF16 rounds](bf16.csv) · [FP16 rounds](fp16.csv) · [Tile-1 control](control.csv) · [Nsight](nsys-kernels.csv) · [Correctness](check.txt) · [GPU telemetry](telemetry.csv)
