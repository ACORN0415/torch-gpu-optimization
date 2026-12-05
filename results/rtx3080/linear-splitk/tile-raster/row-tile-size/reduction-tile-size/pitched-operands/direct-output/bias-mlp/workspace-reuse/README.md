# Reusing a caller-owned Split-K workspace

[한국어](README.ko.md)

The standalone GEMM optionally takes contiguous FP32 storage of shape `(splits, M, N)`. It rejects invalid strides, sizes, devices, dtypes and storage aliases with any operands or outputs. The kernels are unchanged. The MLP benchmark uses two views of one arena sized for the larger GEMM. The two GEMMs are ordered on one CUDA stream, and the first reduction finishes reading before the second GEMM writes. A caller must keep the storage alive through execution and graph replay and order any reuse across streams.

The comparison uses the same two biased linear layers with GELU and residual as the parent experiment, with four splits per layer. The fused baseline allocates scratch in each call. The alternate supplies the same resident arena on every call. CUDA Graph and synchronized wall time both use interleaved 50-call batches; the wall measurement includes Python dispatch and validation. Each configuration was measured in three processes with separate seeds. The eager incremental PyTorch allocator peak is the change above the existing allocations. It excludes preallocated workspace, which is listed separately. Both workspaces are retained in the benchmark as needed; no device-wide peak is inferred.

RTX 3080, driver 610.88, PyTorch 2.14.1+cu126, Triton 3.8.0, Nsight Systems 2025.5.2. Source commit `f03a208`.

```sh
for seed in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_bias_mlp_bench --workspace-sweep --seed "$seed" --out "seed-$seed.csv"
done
for mode in fused reuse; do
  nsys profile --trace=cuda --sample=none --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o "$mode" python -m torch_gpu_optimization.linear.benchmarks.linear_bias_mlp_bench --profile "$mode" --profile-splits 4
done
```

## Results

Medians across three processes in µs.

| Rows | Method | CUDA Graph | Eager batch | Resident scratch bytes | Eager incremental peak bytes |
|---|---|---:|---:|---:|---:|
| 65 | PyTorch | 46.26 | 96.35 | 0 | 0 |
| 65 | Fused, allocate | 25.95 | 237.48 | 0 | 2,131,456 |
| 65 | Fused, reuse | 25.62 | 209.08 | 2,130,960 | 0 |
| 129 | PyTorch | 191.49 | 176.68 | 0 | 0 |
| 129 | Fused, allocate | 90.58 | 221.38 | 0 | 8,456,704 |
| 129 | Fused, reuse | 93.94 | 191.51 | 8,456,208 | 0 |

Nsight records two GEMMs and two reductions for both fused paths. Reuse reduces the measured eager wall latency relative to the allocating Triton path. The benefit does not consistently carry over to Graph replay. PyTorch is fastest in the two eager comparisons and the table excludes any allocations outside PyTorch's allocator.
