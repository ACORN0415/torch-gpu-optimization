# Process multiple features per ordered SpMM CTA

[한국어](README.ko.md)

`edge_grid_csr_spmm(..., feature_tile=2)` or `feature_tile=4` lets a CTA compute multiple output features where the width permits. The COO ordinal scan, dedicated split-row reduction and empty-row fill use the same feature tile. Ordinals, CSR column indices and sparse values are shared within the CTA. The prepared row plan and output allocation are unchanged. The default tile remains one feature per CTA. An input width of one uses that same path for every tile setting.

The RTX 3080 comparison uses the same prepared plan, inputs, output, CUDA Graph method and edge chunk size. The primary comparison requests tile 4 and exercises widths 1–4, including the width-1 control and width 2 where the request is rounded down. Both chunk sizes are covered and each matrix, dtype, width and chunk-size group uses three seeds and nine randomized matched rounds.

| Output width | Faster groups | Median reduction in CUDA Graph replay |
| ---: | ---: | ---: |
| 1, unchanged control | 2/12 | −0.07% |
| 2 | 16/20 | 11.70% |
| 3 | 5/20 | −5.36% |
| 4 | 20/20 | 34.85% |

At width 4, the BF16, 128-edge ca-AstroPh case changed from 54.10 to 21.07 µs, bcsstk17 from 38.42 to 20.19 µs, and Wiki-Vote from 13.63 to 7.87 µs. The separate tile-2 comparison at widths 3 and 4 used four fixtures and fresh seeds. Against its own tile-1 control, its median changes were −36.06% at width 3 and 23.15% at width 4. Both tile sizes remain explicit choices.

Nsight Systems traced 32 width-4 Wiki-Vote calls per version. Both were single launches. The grid changed from 1,516 by 4 CTAs to 1,516 by 1. Registers per thread rose from 37 to 44 and shared memory per CTA from 32 to 128 bytes. The measured kernel median fell from 11.97 to 6.78 µs. GPU timing and profiling held the shared RTX 3080 lock after checking CUDA compute processes.

All 264 paired cases passed their FP64 reference checks and CUDA Graph replay after changing inputs. The maximum difference from tile 1 was `9.54e-7`, consistent with a different addition order. The separate 288-case regression suite checked bitwise repeated results within each tile, boundary rows, empty rows and changed-input Graph replay.

## Reproduce

Set `MATRICES` to the input archive directory and use the [parent benchmark environment](../../README.md#reproduce).

```sh
bench=results/rtx3080/sparse-spmm/skinny-coo-grid
scratch=$(mktemp -d)
export PYTHONPATH="$PWD/src"
flock -w 60 /tmp/rtx3080-research.lock bash -ceu '
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)"
  python "$1/check_compact.py"
  python "$1/bench_empty_bitmap.py" --compare feature-tiles --widths 1 2 3 4 --seeds 1123 1151 1181 \
    --fixtures uniform-95 "$2/wiki-Vote.txt.gz" "$2/ca-AstroPh.txt.gz" "$2/bcsstk17.tar.gz" \
    "$2/ca-GrQc.txt.gz" "$2/email-Eu-core.txt.gz" --out "$3/bf16.csv"
  python "$1/bench_empty_bitmap.py" --compare feature-tiles --dtype fp16 --widths 2 3 4 --seeds 1213 1249 1277 \
    --fixtures "$2/p2p-Gnutella08.txt.gz" "$2/ca-AstroPh.txt.gz" "$2/email-Eu-core.txt.gz" "$2/bcsstk17.tar.gz" \
    --out "$3/fp16.csv"
  python "$1/bench_empty_bitmap.py" --compare feature-tiles --feature-tile 2 --widths 3 4 --seeds 1301 1327 1361 \
    --fixtures "$2/wiki-Vote.txt.gz" "$2/ca-AstroPh.txt.gz" "$2/bcsstk17.tar.gz" "$2/p2p-Gnutella08.txt.gz" \
    --out "$3/pairs.csv"
' bash "$bench" "$MATRICES" "$scratch"
python "$bench/compact-ordered/feature-tiles/summarize.py" --out "$scratch/summary.csv" "$scratch/bf16.csv" "$scratch/fp16.csv"
```

For the two Wiki-Vote profiles use `--compare feature-tiles --widths 4 --seeds 1123` with `--profile col128` or `--profile fused128`, and enable Nsight Systems CUDA profiler API capture and CUDA Graph node tracing.

[Primary summary](summary.csv) · [Two-feature summary](pairs-summary.csv) · [BF16 rounds](bf16.csv) · [FP16 rounds](fp16.csv) · [Two-feature rounds](pairs.csv) · [Nsight kernels](nsys-kernels.csv) · [Correctness](check.txt) · [GPU telemetry](telemetry.csv)
