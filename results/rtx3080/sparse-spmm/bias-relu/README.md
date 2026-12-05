# Fused bias and ReLU for hybrid CSR SpMM

The Tensor Core, residual CSR and empty-row paths apply an optional FP32 channel bias before an optional ReLU. Empty matrix rows produce the transformed bias. The two operations run before the final output store. The existing computation and output shape are retained.

RTX 3080, FP16 CSR and dense values with FP32 outputs, using the same compact plan, four warps and the same final-tile specialization for all epilogue candidates. The allocating-eager control adds the bias to a new tensor and applies ReLU in place on that tensor. The in-place control applies both operations to the SpMM output. The compiled control uses `torch.compile` for the pointwise function only, after the same SpMM. Profiles and timing exclude compilation and preparation.

Each latency cell gives Graph / eager in µs. Medians pool 204 batches per method and clock from three processes, with 12 calls per batch.

| Input | Fused SpMM | Allocating eager post-op | In-place post-op | Compiled post-op |
| --- | ---: | ---: | ---: | ---: |
| bcsstk17, width 67 | 32.59 / 85.59 | 43.09 / 129.24 | 42.07 / 122.56 | 38.74 / 206.62 |
| bcsstk17, width 137 | 50.77 / 87.36 | 85.59 / 132.94 | 84.22 / 124.65 | 67.33 / 205.34 |
| ca-HepTh, width 67 | 86.87 / 96.00 | 196.86 / 209.39 | 196.52 / 209.77 | 141.18 / 212.02 |

Graph latency fell by 15.9%, 24.6% and 38.5% versus the fastest separate Graph path (the compiled pointwise control) in table order. Fused also led the fastest separate eager path in every fixture. The compiled pointwise path's eager wall time includes invoking the compiled function separately from SpMM.

On bcsstk17 width 137, warmed incremental peak PyTorch tensor allocation was 6,013,952 bytes fused or in place, compared with 12,027,904 bytes for the allocating or compiled post-op. The same ratio held on the other fixtures. These peaks exclude reusable plans and inputs and were measured outside CUDA Graph capture.

Nsight Systems recorded 32 Graph replays per bcsstk17 width-137 path. Fused used one kernel with a median of 51.59 µs. The compiled control used SpMM plus one pointwise kernel with median 16.70 µs. The in-place control used SpMM plus two pointwise kernels with medians 16.91 and 16.42 µs. [Kernel summaries](profile/)

All maximum absolute errors against PyTorch CSR plus the same requested operation were at most 1.91e-5. FP16/BF16 replay tests used mixed and all-empty outputs, changed dense inputs and biases, odd width, strided output, and isolated bias or ReLU in addition to the joint epilogue.

```sh
for phase in 1 2 3; do
  for case in 'bcsstk17.tar.gz 67' 'bcsstk17.tar.gz 137' 'ca-HepTh.txt.gz 67'; do
    read -r matrix width <<< "$case"
    python -m torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_hybrid_bench --epilogue-sweep --matrix "results/local/spmm-matrices/$matrix" \
      --width "$width" --phase "$phase" --out "results/local/spmm-epilogue/$matrix-v$width-$phase"
  done
done
```
