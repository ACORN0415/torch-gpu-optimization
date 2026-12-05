# SDDMM row ordering on RTX 3080

[한국어](README.ko.md)

This experiment isolates row order in one FP16/BF16 hybrid SDDMM implementation. Natural order, reverse Cuthill–McKee (RCM) on the bipartite graph, and the BSMR authors' exported row permutation all use our panel-local column order, the same 64-of-256 tile threshold, and the same Tensor Core and SIMT kernels. BSMR's authors combine their own row and column clustering with a separate sparse format and CUDA kernels. Here their row planner supplies metadata to our original-CSR scatter. [BSMR paper](https://link.springer.com/article/10.1007/s11227-026-08606-2) · [Pinned author code](https://github.com/CX9898/BSMR-SDDMM/tree/2072fd187688242c978f4a452ee3ff255e4c28d7)

The three masks come from SuiteSparse and SNAP. The Matrix Market parser expands the symmetric bcsstk17 input. The SNAP loader preserves numeric node IDs, including empty positions, so ca-GrQc has 26,197 rows and columns under this representation. The BSMR exporter preserves its active-row ordering and appends empty rows. [bcsstk17](https://sparse.tamu.edu/HB/bcsstk17) · [email-Eu-core](https://snap.stanford.edu/data/email-Eu-core.html) · [ca-GrQc](https://snap.stanford.edu/data/ca-GrQc.html)

## Measurement

All methods use identical features within each trial and write FP32 dots to preallocated, original-CSR-order buffers. Each output is checked against independently accumulated FP64 dots. CUDA Graph replay is checked again after changing the input sign and filling output buffers with NaNs. Graph and synchronized eager times are sampled separately, with randomized method order on each round. Logical plan bytes count the persistent GPU tensors. Temporary PyTorch bytes measure additional allocated bytes in one warmed, prebound call.

Native BSMR setup time is the median of three fresh process samples with an initialized CUDA context. It includes the synchronized upstream row planner and excludes I/O, author column planning and export. The RCM timer includes construction of the CPU bipartite graph and its ordering. The measured hybrid plan time includes CPU packing and synchronized upload after warmup, with rotated method order. The reuse estimates divide added setup time by the observed saving per Graph call when the candidate wins a majority of trials and the median absolute saving is positive.

## RTX 3080 results

There were 72 matrix, precision, width and seed combinations per session, across FP16 and BF16, widths 32, 79, 128 and 257, and three seeds. Two separate-grid sessions and one one-grid session validated the same 72 conditions. The largest absolute error against FP64 was 0.000086. All warmed prebound calls reported zero additional PyTorch allocation above the inputs, output and resident plan.

| Matrix | BSMR Graph reduction, separate sessions A / B | BSMR Graph reduction, one grid | RCM Graph reduction, one grid | BSMR extra plan bytes |
| --- | ---: | ---: | ---: | ---: |
| bcsstk17 | −24.12% / −23.41% | −26.24% | −5.50% | +169,980 |
| email-Eu-core | 8.26% / 7.56% | 9.65% | 1.61% | +15,470 |
| ca-GrQc | −3.23% / −7.26% | 22.83% | 21.93% | +201,770 |

Entries are medians of same-input ratios versus natural order with the same launch policy. Negative values mean higher latency. Plan bytes are differences versus natural order. On bcsstk17, the BSMR permutation raised the number of SIMT edges from 60,374 to 87,299 and Nsight Systems showed a longer SIMT kernel. On email-Eu-core, it moved 3,962 edges from SIMT to Tensor Core tiles. Graph time improved in 71 of 72 paired comparisons across the three sessions, while eager gains were inconsistent. An estimated 76,000–82,000 Graph calls would amortize preparation versus natural order at these observed savings.

On ca-GrQc, an all-SIMT natural plan avoids separate Tensor Core launch overhead. One-grid reduced mixed-plan Graph time enough that both reordered plans beat natural order in 24 of 24 trials. RCM recovered its extra setup in about 1,300 Graph calls versus about 131,000 for BSMR. BSMR's one-grid Graph median paired gain over RCM was 1.30%, requiring roughly 2.8 million calls to cover the extra preparation at the observed saving. Median synchronized eager time remained higher for both reordered plans in the one-grid session.

[Paired results and estimated break-even](summary.csv) · [Nsight kernel summaries](profile/)

## Reproduce

Run from the repository root with the [source environment](../../../../README.md#repository-layout) and place the named matrix archives in `results/local/spmm-matrices`. The committed `*.rows.json` files contain only generated row permutations and setup measurements. The benchmark verifies the input CSR hash, author commit and alpha before using a saved order.

```bash
module=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_row_order_bench
assets=results/rtx3080/sparse-sddmm/row-order
out=results/local/sddmm-row-order
for fixture in bcsstk17.tar.gz email-Eu-core.txt.gz ca-GrQc.txt.gz; do
  name=${fixture%%.*}
  python -m "$module" --matrix "results/local/spmm-matrices/$fixture" \
    --bsmr-rows "$assets/$name.rows.json" --out "$out/$name-separate-a.csv"
done
```

For the second session add `--order-seed 719`. For the one-grid test add `--one-grid --order-seed 553`. To profile, replace the output argument with `--widths 128 --dtypes fp16 --seeds 1 --profile natural` or `--profile bsmr` and use Nsight Systems' CUDA profiler API capture range with CUDA Graph node tracing.

To regenerate the native order, clone the pinned author source separately and compile the [exporter](../../../../src/torch_gpu_optimization/sparse/sddmm/native/export_bsmr_rows.cu) with its sources and a complete CUDA toolkit. From the repository root, set `upstream` to the pinned checkout path:

```bash
test "$(git -C "$upstream" rev-parse HEAD)" = 2072fd187688242c978f4a452ee3ff255e4c28d7
mkdir -p results/local/sddmm-row-order
sources=()
for source in "$upstream"/src/*.cpp "$upstream"/src/*.cu; do
  if [[ ${source##*/} != main.cu ]]; then
    sources+=("$source")
  fi
done
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -O3 -DNDEBUG -std=c++17 -arch=sm_86 -rdc=true \
  --default-stream legacy -Xcompiler=-fopenmp -I"$upstream/include" "${sources[@]}" \
  src/torch_gpu_optimization/sparse/sddmm/native/export_bsmr_rows.cu -lcusparse -lcurand \
  -o results/local/sddmm-row-order/export-bsmr-rows
```

Pass `--bsmr-exporter results/local/sddmm-row-order/export-bsmr-rows` and point `--bsmr-rows` at a new local JSON path. The harness prepares the canonical SMTX mask, runs the exporter with alpha 0.3 by default and records the exact CSR fingerprint.

[Adaptive 64-row bands](adaptive-bands/)
