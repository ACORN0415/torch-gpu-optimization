# Low-precision output stores for hybrid SpMM

The Tensor Core, residual CSR and empty-row branches accumulate and apply bias and ReLU in FP32. The output tensor can use BF16 or FP16, with conversion only when writing the result. The default remains FP32.

RTX 3080, FP16 CSR and dense operands, a FP32 channel bias and BF16 output in these benchmarks. Direct BF16 output is compared with the same fused FP32 computation followed by a PyTorch cast, and with the same SpMM followed by compiled bias, ReLU and BF16 conversion. Compilation and planning are outside timing. All measurements use warm CUDA Graph replay or synchronized eager wall time.

Each cell is Graph / eager latency in µs. Medians pool 222 timing batches per method and clock across three processes, at 12 calls per batch.

| Input | Direct BF16 | Fused FP32 then cast | Compiled bias, ReLU and cast |
| --- | ---: | ---: | ---: |
| bcsstk17, width 67 | 31.32 / 87.06 | 38.31 / 116.61 | 37.72 / 191.98 |
| bcsstk17, width 137 | 49.66 / 89.71 | 63.36 / 118.78 | 62.51 / 192.69 |
| ca-HepTh, width 67 | 71.59 / 91.79 | 127.74 / 139.95 | 127.32 / 194.82 |

Compared with the fastest separate Graph path, direct BF16 reduced latency by 17.0%, 20.5% and 43.8%. It led both conversion controls in each process and clock. On bcsstk17 width 137, warmed incremental peak PyTorch tensor allocation fell from 9,020,928 to 3,006,976 bytes. The other fixtures fell from 4,552,192 to 1,610,752 and from 28,536,320 to 9,661,952 bytes. This allocator measurement excludes resident input and plan buffers and CUDA Graph pools.

A separate direct comparison found zero bit-pattern differences from the same hybrid FP32 kernel followed by a BF16 cast across 20,534,034 elements from the nine seeded inputs. Against rounded PyTorch CSR results, the few differences include rounding thresholds reached from different FP32 accumulation orders. The largest absolute difference was 0.125, with all fixtures passing the BF16 tolerance. FP16 output also matched an explicit cast on empty rows with a bias that overflows the FP16 range.

Nsight Systems captured 32 bcsstk17 width-137 Graph calls per path. The direct output used one kernel at 50.13 µs median. The explicit cast and compiled pointwise variants each used two, with postprocessing medians of 11.75 and 11.86 µs. [Kernel summaries](profile/)

```sh
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 67' 'bcsstk17.tar.gz 137' 'ca-HepTh.txt.gz 67'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --cast-sweep --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-bf16-store/$matrix-v$width-$phase"
  done
done
```
