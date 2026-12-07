# Narrow QK tail for packed CSR attention

[한국어](README.ko.md)

The prototype replaces the final partial feature tile in the packed SIMT path with its own next-power-of-two tile when the tail is at most half of a full tile. Full tiles in that loop omit the feature mask. Edge and row masks remain in both paths. The packed row groups, QK scaling, softmax, value computation and output allocation are identical.

The comparison uses the original implementation from `51a1218`, two rows per CTA, BF16 Q/K/V, value width 67 and the same caller-provided FP32 output. The packed schedule uses QK16 and V16. The online schedule uses QK32 on short rows and streams long rows in 32-edge tiles. The recorded timings are medians of 11 shuffled matched rounds per input and seed, using 32 calls per captured graph. Width 64 is an exact multiple of both QK tile widths and exercises the control path.

| QK width | Paired cases | Median CUDA Graph replay time reduction | Range |
| ---: | ---: | ---: | ---: |
| 33 | 18 | 0.43% | −0.35% to 2.75% |
| 47 | 8 | −0.26% | −3.03% to 5.58% |
| 64, control | 8 | −0.39% | −6.84% to 0.63% |

Widths 33 and 64 matched the baseline bitwise. At width 47, the smaller tile changes reduction order. The largest difference from the baseline was `3.58e-7` and both implementations matched the sampled FP64 reference within tolerance. Every graph replay matched its own eager output bitwise after Q and V changed. Nsight Systems traced 128 calls per version for ca-GrQc at width 33 in the online schedule. Each launch used 4,115 CTAs with 128 threads per CTA, 155 registers per thread and 256 bytes of shared memory per CTA. The median kernel duration moved from 54.31 to 53.79 µs.

The prototype stays in this experiment because the small width-33 gain did not hold at width 47 and was on the scale of the width-64 control variation. RTX 3080 measurements held the shared lock and started with an empty CUDA compute-process list. WSL reported 32% utilization at the start of the second run. Windows desktop activity was not continuously measured.

## Reproduce

Use a disposable worktree at `51a1218` and set `REPORT` to this report directory's absolute path and `MATRICES` to the matrix archive directory. The run used Python 3.10, PyTorch 2.14.1+cu126 and Triton 3.8.0.

```sh
scratch=$(mktemp -d)
git show 51a1218:src/torch_gpu_optimization/sparse/attention/sparse_row_softmax.py > "$scratch/full.py"
git apply --unidiff-zero "$REPORT/prototype.patch"
export PYTHONPATH="$PWD/src"
flock -w 60 /tmp/rtx3080-research.lock bash -ceu '
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)"
  python "$1/bench.py" --baseline "$3/full.py" --q-width 33 --out "$3/width33.csv" \
    --matrices "$2/ca-GrQc.txt.gz" "$2/wiki-Vote.txt.gz" "$2/bcsstk17.tar.gz"
  for width in 47 64; do
    python "$1/bench.py" --baseline "$3/full.py" --q-width "$width" --seeds 67 97 \
      --out "$3/width$width.csv" --matrices "$2/ca-GrQc.txt.gz" "$2/wiki-Vote.txt.gz"
  done
' bash "$REPORT" "$MATRICES" "$scratch"
python "$REPORT/summarize.py" --out "$scratch/summary.csv" "$scratch"/width*.csv
```

[Nsight kernels](nsys-kernels.csv) · [Matched pairs](summary.csv) · [Width 33](width33.csv) · [Width 47](width47.csv) · [Width 64](width64.csv) · [Fixture hashes](fixtures.sha256) · [GPU telemetry](telemetry.csv)
