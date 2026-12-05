# Selective fill for hybrid Tensor Core CSR attention

The static plan assigns rows to Tensor Core windows, active SIMT rows and truly empty rows outside the windows. The new path fuses zero stores for only the last group into the SIMT launch. The old hybrid control still zero-initializes the whole output before running SIMT and the Tensor Core window kernel. Packed SIMT runs the original mask and fuses its own empty-row fill. All paths use BF16 Q/K/V and return FP32.

RTX 3080 pooled medians in µs from 36 batches per method and clock over three processes. The two synthetic hybrid paths process 32,768 of 65,536 edges in Tensor Core windows. The email-Eu-core hybrid paths have no Tensor Core windows.

| Input | Clock | Selective fill | Full zero | Packed SIMT |
| --- | --- | ---: | ---: | ---: |
| Mixed synthetic | CUDA Graph | 15.66 | 17.88 | 17.49 |
| Mixed synthetic | Eager | 141.46 | 164.73 | 89.01 |
| email-Eu-core | CUDA Graph | 29.48 | 29.82 | 29.78 |
| email-Eu-core | Eager | 114.14 | 135.72 | 103.53 |

The mixed Graph latency fell 12.4% against the old hybrid and 10.5% against packed SIMT. Selective fill led both in all three Graph comparisons. Mixed eager improved 14.1% over the old hybrid but remained slower than packed SIMT. Incremental warmed eager peak allocation was equal across all three methods for each fixture. The new plan stores 548 additional bytes for empty row IDs on email and requires no additional bytes for the mixed mask.

Nsight Systems captured 32 mixed Graph replays. The old hybrid had a separate fill kernel with a 1.50 µs median. Selective fill reduced the Graph GPU kernel count from three to two and the median sum of kernel durations from 12.86 to 11.68 µs. [Kernel summaries](profile/)

Both paths passed the shared FP64-based reference check. Focused checks covered an all-empty mask, an uncovered empty tail and a large SIMT remainder that uses the CSR fallback alongside a Tensor Core window. The fallback may still write every row before the Tensor Core overwrite. [Check log](check.log)

```bash
PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/selective-fill/check.py
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --window-fixture mixed --value-dtype bf16 \
    --phase "$phase" --out "results/local/attention-window-selective-fill/mixed-$phase"
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --attention-windows --value-dtype bf16 \
    --matrix results/local/spmm-matrices/email-Eu-core.txt.gz --phase "$phase" \
    --out "results/local/attention-window-selective-fill/email-$phase"
done
```
