# Contiguous empty rows in hybrid SpMM

[한국어](README.ko.md)

The ordinary hybrid kernel fills empty rows from a list of row IDs. This experiment retains that path for scattered rows and gives sufficiently long runs their own flattened, aligned output intervals. A fill tile stores directly into the dense output. It needs no intermediate output buffer. The run tiles can use a separate Triton kernel or the suffix of the existing combined grid. The combined variant preserves the main task and channel indices and masks unused suffix slots. A single-run control uses PyTorch `zero_()` on the matching contiguous slice. The initialized and computed rows are disjoint.

The run planner only selects the new layout when the interval descriptors require fewer bytes than the row IDs they replace. The existing plan is retained for fallback. Consequently the measured reduction is in fill metadata consumed by the kernel, and the optional plan adds device metadata. A prepared callable reuses the partition and launch choices for fixed buffers. Pitched output, bias or ReLU, work permutations, and other output widths use the ordinary hybrid plan.

## Reproduce

Run from the repository root with the [source environment](../../../../../README.md#repository-layout).

```bash
python results/rtx3080/sparse-spmm/row-window-hybrid/empty-runs/check.py
for dtype in fp16 bf16; do
  python -m torch_gpu_optimization.sparse.spmm.sparse_spmm_empty_runs_bench \
    --matrix-dir results/local/spmm-matrices \
    --matrices tail runs dispersed ca-GrQc.txt.gz ca-HepTh.txt.gz p2p-Gnutella31.txt.gz wiki-Vote.txt.gz \
    --widths 64 67 128 --blocks 1024 2048 4096 --input-dtype "$dtype" \
    --out "empty-runs-$dtype.csv"
done
```

## RTX 3080 results

The first sweep used three synthetic patterns at 65536×32768 and four real matrices, output widths 64, 67 and 128, FP16/BF16 inputs and FP32 outputs, and three seeds. It completed 126 trials with nine randomized timing batches per method and clock. The bound variant was then checked in 90 more trials in separate processes with five of the fixtures and the same widths and dtypes. Every tested route matched its corresponding ordinary hybrid control bit for bit with poisoned output and changed dense input. Separate GPU checks verified the reference and output guards for 48 case-method pairs, including odd widths, low-precision outputs, and all-empty and no-run cases. [Validation log](correctness.txt)

The table uses the median of per-seed medians. Paired gains use the median of the three per-seed latency ratios. The selected granularity is a 2,048-element fill tile.

| Width-67 workload | Input | Ordinary Graph (µs) | Combined-run Graph (µs) | Paired gain |
| --- | --- | ---: | ---: | ---: |
| ca-GrQc | FP16 | 26.21 | 22.97 | 12.4% |
| ca-HepTh | FP16 | 63.29 | 57.18 | 10.5% |
| ca-HepTh | BF16 | 63.29 | 56.93 | 11.1% |
| Multiple synthetic runs | FP16 | 44.00 | 35.93 | 19.1% |
| One synthetic tail | FP16 | 43.30 | 35.30 | 18.3% |

The combined version won all three seeds in these cases. The one-tail PyTorch span control was close at 35.46 µs versus 35.30 µs. Wiki-Vote's low run coverage produced little change. At width 64 and 128, the effect was generally smaller. Creating a matching run plan for ca-HepTh at width 67 replaced 235,476 bytes of grouped fill metadata with 114,044 bytes read by the candidate. The original plan remains resident, and those 114,044 bytes are also the candidate's additional retained fill metadata.

For fixed buffers, `bind_empty_run_hybrid_spmm(..., fuse_run_fill=True)` returns a callable. On FP16 ca-GrQc at width 67 in the independent binding run, the ordinary eager call took 106.82 µs, the per-call grid preparation took 116.78 µs end to end, and the bound call took 100.85 µs. Binding took 40.47 µs once. The bound path preserved the CUDA Graph benefit. It won two of three eager seeds for this case, and the sweep showed no consistent eager advantage. The regular hybrid API uses row-ID filling. [Paired Graph and eager comparisons](paired-grid.csv) · [Binding trials](paired-bound.csv) · [Raw FP16](grid-fp16.csv) · [Raw BF16](grid-bf16.csv)

Nsight Systems captured one kernel per combined call. On ca-HepTh width 67 the median fell from 66.97 to 60.00 µs. The two-kernel variant measured 42.68 µs for the hybrid kernel and 19.62 µs for the run fill. Wiki-Vote was nearly flat at 58.37 and 58.59 µs. [Nsight kernel summaries](profile/) · [Input and source hashes](environment.json)

To rerun the binding stage, use `--blocks 2048` and `--matrices tail runs ca-GrQc.txt.gz ca-HepTh.txt.gz wiki-Vote.txt.gz` with the same remaining arguments. The first sweep used the source revision of the experimental module before the bound callable was added. The raw CSVs preserve that comparison.
