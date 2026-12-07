# COO edge chunks for small-width SpMM

[한국어](README.ko.md)

[Follow-up with a compact, deterministic CSR edge grid](compact-ordered/README.md)

SNACK-COO motivates assigning fixed contiguous nonzero chunks to CTAs separately for each output feature. This Triton experiment uses COO row IDs derived from CSR, cached once per mask. The direct variants atomically add each product. The scan variants use the sorted row order to aggregate a chunk's same-row products before the final per-segment atomic update. Both clear the output on each call. This is a forward comparison with existing repository kernels. [SNACK-COO paper, section 3.2](https://arxiv.org/html/2610.04093v1#S3.SS2)

RTX 3080, feature widths 1, 2 and 4, identical values and dense inputs within each group, FP32 accumulation and caller-supplied FP32 output. The discovery inputs are Wiki-Vote, bcsstk17 and a 4,096 by 4,096 synthetic mask with 205 unique entries per row. Four other real masks use both FP16 and BF16 in held-out runs. Each group uses three seeds and nine rounds of randomized method order. The comparison is against Natural CSR and two cuSPARSE algorithms, including the prepared ALG3 path. Preparation is outside timing. Output initialization is inside the COO timing. Best-in-family selections below summarize the sweep.

| Input | Widths | Reduction against the fastest checked CSR or cuSPARSE baseline |
| --- | --- | --- |
| Wiki-Vote, BF16 | 1, 2, 4 | 40.4–60.2% |
| ca-AstroPh, both dtypes | 1, 2, 4 | 7.1–37.7% |
| ca-GrQc, both dtypes | 1, 2, 4 | 21.3–49.1% |
| email-Eu-core, both dtypes | 1, 2, 4 | 39.1–44.5% |
| p2p-Gnutella08, both dtypes | 1, 2, 4 | −8.7% to 10.2% |
| bcsstk17, BF16 | 1, 2, 4 | −181.9% to −39.6% |
| Uniform 95% sparse, BF16 | 1, 2, 4 | −331.4% to −91.3% |

The table reports the range of median paired reductions by width and dtype. At Wiki-Vote width 1, the scan measured 4.19 µs in CUDA Graph replay versus 7.06 µs for the fastest compared baseline. Nsight Systems recorded 32 calls per route. The direct COO kernel took 8.19 µs and the scan kernel took 3.78 µs in separate traces, plus a 1.15 µs zero-fill kernel in each. Natural CSR used one kernel. Timings and profiles used the shared RTX 3080 lock after checking for CUDA compute processes. WSL reported 29% and 19% GPU utilization at the two benchmark starts.

All 99 fixture, dtype, width and seed combinations passed an FP64 reference check and a Graph replay check after changing the dense input. The maximum absolute error across routes and checks was `2.16e-6`. The COO plan costs four extra bytes per nonzero, or 414,756 bytes on Wiki-Vote. Across-CTA FP32 atomic ordering can vary. The benchmark prototypes remain separate from production dispatch.

## Reproduce

From the repository root, set `MATRICES` to the fixture directory. The run used Python 3.10, PyTorch 2.14.1+cu126, Triton 3.8.0 and Nsight Systems 2025.5.2.

```sh
bench=results/rtx3080/sparse-spmm/skinny-coo-grid
scratch=$(mktemp -d)
export PYTHONPATH="$PWD/src"
flock -w 60 /tmp/rtx3080-research.lock bash -ceu '
  test -z "$(nvidia-smi -i 0 --query-compute-apps=pid,process_name --format=csv,noheader)"
  python "$1/bench.py" --fixtures uniform-95 "$2/wiki-Vote.txt.gz" "$2/bcsstk17.tar.gz" --out "$3/paired.csv"
  for dtype in fp16 bf16; do
    python "$1/bench.py" --fixtures "$2/ca-AstroPh.txt.gz" "$2/ca-GrQc.txt.gz" \
      "$2/email-Eu-core.txt.gz" "$2/p2p-Gnutella08.txt.gz" --dtype "$dtype" --seeds 131 173 211 \
      --out "$3/holdout-$dtype.csv"
  done
' bash "$bench" "$MATRICES" "$scratch"
python "$bench/summarize.py" --out "$scratch/summary.csv" "$scratch/paired.csv" "$scratch"/holdout-*.csv
```

For profiling, use `--fixtures "$MATRICES/wiki-Vote.txt.gz" --widths 1 --seeds 53 --profile scan128` with Nsight Systems CUDA profiler API capture and CUDA Graph node tracing. Use `natural` and `coo128` for the other traces.

[Summary](summary.csv) · [Discovery timings](paired.csv) · [BF16 holdout](holdout-bf16.csv) · [FP16 holdout](holdout-fp16.csv) · [Nsight kernels](nsys-kernels.csv) · [Fixture hashes](fixtures.sha256) · [GPU telemetry](telemetry.csv)
