# Exact pruning for adaptive SDDMM preparation

[한국어](README.ko.md)

For any 16×16 tile, at most 16 clipped row degrees and 16 clipped column frequencies contribute useful entries. These bounds give a maximum tile occupancy for the entire band. For `E` band edges and a maximum occupancy `C`, the relaxed cost for `t` tiles is `256t + 4max(0,E−Ct)`. Its minimum is attained next to `E/C` when a tile is feasible and `C > 64`; otherwise the all-SIMT cost is a lower bound. A candidate can be skipped whenever this bound meets the current score, because the planner only replaces on strict improvement. The exact signature's column encoding is reused when building the coarse signature.

## CPU preparation

Measured on one CPU thread and one pinned logical CPU. Each row reports the median of five paired calls after warmup. The initial natural or RCM order and input CSR were held fixed, and their creation and device upload were excluded from timing.

| Mask and initial order | Full search | Exact pruning | Speedup |
| --- | ---: | ---: | ---: |
| ca-GrQc, natural | 484.80 ms | 53.19 ms | 9.11× |
| cage12, natural | 2,832.74 ms | 1,326.18 ms | 2.14× |
| wiki-Vote, RCM | 134.20 ms | 101.61 ms | 1.32× |
| cage12, RCM | 2,883.66 ms | 2,895.70 ms | 1.00× |
| Synthetic, disjoint column sets | 82.89 ms | 12.84 ms | 6.45× |
| Synthetic, dense | 157.47 ms | 10.20 ms | 15.43× |

The benchmark checked the same row permutation, exact/coarse selections and cost scores on all 12 inputs and initial orders on every repeat. Independent review also checked 256 randomized CSR cases spanning every tile threshold from 1 to 256 and 10,240 integer bounds. The post-change RTX 3080 test passed six correctness cases. The two focused real-matrix runs matched the original row-order SHA-256 digests and plan scores for every arm. [CPU raw samples](cpu.csv) · [bcsstk17 GPU replay](bcsstk17-gpu.csv) · [email-Eu-core GPU replay](email-Eu-core-gpu.csv) · [GPU correctness](correctness.txt)

## Reproduce

From the repository root with the [source environment](../../../../../../README.md#repository-layout):

```bash
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_row_preparation_bench \
  --matrix-dir results/local/spmm-matrices --repeats 5 --out preparation.csv
python results/rtx3080/sparse-sddmm/row-order/check_adaptive.py
```

For pinned CPU measurements run the first command with `taskset -c` and one allowed CPU ID. The harness reads the baseline planner from commit `c6297f9`; fetch repository history if that commit is absent.
