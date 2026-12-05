# Repeated SpMM matrix suite and CTA load balancing

[한국어](README.ko.md)

`sparse_spmm_suite.py` runs a matrix of fixtures, synthetic dimensions, feature widths, data types and seeds. Each trial compares matched operands and checks the output against FP64 PyTorch CSR, including changed-input CUDA Graph replay. Trials run sequentially on the GPU. The runner saves raw timings, a hashed manifest, preparation and memory metrics, and the empirically fastest method per shape in `winners.csv`. `progress.json` shows completed trials and the current case. `--resume` validates completed trial files and continues the same manifest.

## Scheduling methods

- **Heavy first** assigns early logical CTA IDs to the largest estimated work. The estimate uses the Tensor Core K bin, rounded CSR reduction steps and packed-row capacity. The Tensor Core coefficient is a ranking parameter. Sputnik motivates processing heavy groups early. [Sparse GPU Kernels for Deep Learning, §V-C](https://arxiv.org/pdf/2006.10901#page=6)
- **Interleave** distributes Tensor Core K bins, packed rows, CSR degree bins and fills proportionally across logical CTA IDs, keeping order within a bin. RSH-SpMM distinguishes row classes when balancing work. Libra motivates comparing combined and independent execution on the target GPU. [RSH-SpMM, §3.3.3](https://arxiv.org/html/2603.08734v1#S3.SS3.SSS3) · [Libra, §4.4.1](https://arxiv.org/html/2506.22714v2#S4.SS4.SSS1)

The two work orders reuse the same tile and residual kernels, output slots and launch geometry. The order costs four bytes per first-axis CTA. GPU scheduling still controls which SM executes each block. Each row maintains a single output owner. RoDe supplies a distinct design for situations where the longest row itself needs to be decomposed. [RoDe](https://ppopp24.sigplan.org/details/PPoPP-2024-papers/4/A-Row-Decomposition-based-Approach-for-Sparse-Matrix-Multiplication-on-GPUs)

```python
from torch_gpu_optimization.sparse.spmm.sparse_spmm_balance import make_spmm_work_order
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import bucket_spmm_tile_k, hybrid_spmm

plan = bucket_spmm_tile_k(cpu_plan)
order = make_spmm_work_order(offsets_cpu, plan, strategy="interleave").to(dense.device)
out = hybrid_spmm(offsets, columns, values, dense, plan.to(dense.device), work_order=order)
```

## Run the suite

```bash
python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_suite --matrix-dir results/local/spmm-matrices \
  --out results/local/spmm-suite-fp16 --synthetic-shapes 1537x2048 4097x6144 8192x8192 \
  --widths 64 67 128 --seeds 1 2 3
python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_suite --matrix-dir results/local/spmm-matrices \
  --out results/local/spmm-suite-bf16 --fixtures mixed-k bcsstk17.tar.gz \
  --synthetic-shapes 1537x2048 8192x8192 --widths 64 67 --dtypes bf16 --seeds 1 2 3
for dtype in fp16 bf16; do
  python -m torch_gpu_optimization.sparse.spmm.sparse_spmm_rank_schedules --suite "results/local/spmm-suite-$dtype" \
    --out "results/local/spmm-suite-$dtype/schedule-ranking.csv"
done
```

The ranking script compares each work order with its matching unscheduled control using the ratio of the two batch medians for each seed. It selects the lowest median ratio within that control's family and retains the control when neither candidate improves it. The output also reports the number of seed-level wins and the worst seed.

## Measure and dispatch each branch

`tune_spmm_branch_warps` times Tensor Core work with two or four warps and residual work with one, two or four warps. It reuses plan storage in isolated branch views. The experiment takes the winning pair and measures the original plan end to end against the combined kernel, two static orders and fixed split controls. Tuning runs outside graph capture. The experiment records the time to tune, including preparation and any first-use compilation.

```python
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_branch_tune import tune_spmm_branch_warps

settings = tune_spmm_branch_warps(offsets, columns, values, dense, plan_gpu, small_tail=True)
output = hybrid_spmm(offsets, columns, values, dense, plan_gpu, small_tail=True,
                     num_warps=settings.num_warps, residual_warps=settings.residual_warps)
```

```bash
python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_branch_bench --matrix-dir results/local/spmm-matrices \
  --out results/local/spmm-branch-timing.csv
```

## RTX 3080 measurements

The suite completed 90 FP16 and 18 BF16 trials with nine methods per trial and nine timing batches per method. Synthetic shapes were 1537×2048, 4097×6144 and 8192×8192. FP16 used both synthetic mask families at all three sizes and four real matrices (bcsstk17, ca-GrQc, email-Eu-core and ca-HepTh). BF16 used mixed-k at two sizes and bcsstk17. Each cell used three seeds for sparse values and dense features, and the tested output widths were 64, 67 and 128 (64 and 67 for BF16). All 972 method trials passed reference and changed-input replay checks. The maximum initial absolute error was 1.53e-5.

| Case | Matched schedule | Default → scheduled pooled median | Median gain across paired seeds | Worst seed gain |
| --- | --- | ---: | ---: | ---: |
| FP16 bcsstk17, width 64, gather | Heavy first | 17.09 → 14.43 µs | 15.4% | 15.0% |
| FP16 ca-HepTh, width 128, gather | Interleave | 102.50 → 87.23 µs | 14.9% | 14.9% |
| FP16 ca-GrQc, width 64, prepared | Interleave | 22.78 → 20.61 µs | 9.9% | 9.5% |
| BF16 bcsstk17, width 64, gather | Heavy first | 17.41 → 14.50 µs | 16.6% | 16.5% |

FP16 selected the default in 36 of 60 matched groups, interleaving in 17 and heavy first in 7. BF16 selected the default in 8 of 12 groups and heavy first in 4. Selection is per fixture, output width, dtype and weight source. The CSV keeps wins and worst-seed gains so callers can require repeatable gains before creating a cached work order. [FP16 ranking and raw results](fp16/) · [BF16 ranking and raw results](bf16/)

The original suite CSVs preserve measured preparation times. The first scheduled transfer in each process included lazy CUDA initialization. Graph replay measurements were taken after warmup. The current runner initializes CUDA before timing order construction and synchronizes the transfer before stopping that timer. The revised runner completed and resumed a 12-trial check. In that check, per-case preparation medians ranged from 0.85 to 2.33 ms. [Preparation check](preparation-check/)

### Nsight Systems

Each file summarizes 32 graph nodes of the same fused kernel. In the matched width-64 pair, bcsstk17 gather changed from 17.41 to 14.85 µs with heavy first. Prepared ca-GrQc changed from 25.06 to 22.40 µs with interleaving at width 64. The width-67 ca-GrQc isolated trace was effectively flat (37.41 → 37.63 µs), despite a positive paired gain in the repeated benchmark. The width-67 result needs independent replication. [Kernel summaries](profile/)

### Independent branch tuning

Across 18 FP16 trials, the tuned split was slower than the fastest combined variant every time. The winning combined variant was W4 in 3 trials, W2 in 9, and heavy first in 6. For example, mixed-k 1537×2048 at width 64 and seed 1 took 4.67 µs with the individually tuned W4/W4 pair and 2.82 µs with the combined W4 kernel. Separate probes can choose different warp counts for each branch. Combined execution remained the selection in this sweep. [Branch timings](branch-timing.csv) · [Run metadata](branch-timing.json)

The [matched cuSPARSE comparison](cusparse/) adds three native library controls to the repeated suite.
