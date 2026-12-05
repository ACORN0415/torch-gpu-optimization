# Batched and packed Q/K projection before SDDMM

[한국어](README.ko.md)

The benchmark measures the complete path from the feature projections to FP32 SDDMM output in the original CSR order. Each input family compares the same projection algebra.

- **Independent inputs:** two calls to `torch.mm` versus one `torch.bmm`. The two source matrices and weights are stored in batch-shaped tensors and are reused without stacking on each call.
- **Shared input:** two GEMMs, a `torch.bmm` using a zero batch stride for the shared input, and one GEMM with packed Q/K weights. The packed GEMM returns two views of the same output. The query starts at column zero and the key starts at the next aligned block. Each view reads only the requested feature width.

Each route tests unpadded and 16-element-aligned blocks and three SDDMM tail geometries. With two GEMMs or BMM, the row stride is one block. One GEMM produces both blocks in the same row, so the SDDMM views use a row stride of two blocks. The timed comparison includes the producer and the consequence of that layout for the consumer. Feature buffers are preallocated, and the reused packed weights are prepared before the timed graph.

## Primary results

The two input families each contain 48 paired conditions on RTX 3080. The comparison uses the best measured alignment and SDDMM geometry for each method. Percentages are medians of paired end-to-end latency reductions. [Primary samples](primary.csv)

| Input and alternative | Faster than two GEMMs | Median decrease versus two GEMMs |
|---|---:|---:|
| Independent, BMM | 35/48 | 10.09% |
| Shared, BMM | 32/48 | 8.36% |
| Shared, packed one GEMM | 48/48 | 26.74% |

For shared input, the packed route also beat shared-input BMM in 48/48, by a median of 20.48%. Independent-input BMM had a worst primary regression of 18.22% on bcsstk17 at width 257 and reduction 512. The shared-input packed path retained the lead across those tested conditions.

On bcsstk17 with BF16 width 79, reduction 128 and seed 43, the three shared-input routes took 70.61 µs (two GEMMs), 65.54 µs (BMM) and 53.97 µs (packed). All used 3,511,680 bytes of feature output backing storage. Packed weight storage was 40,960 bytes versus the original pair's 40,448 bytes. Its separate CUDA-event packing cost was 126.98 µs in that case, equivalent to about eight calls of the measured saving versus two GEMMs or eleven calls versus BMM.

## Holdout and correctness

The holdout used BF16, two additional CSR patterns, widths 17, 127 and 383, reduction width 192, a different seed and tile cutoff 96. The packed route won all nine shared-input cases against both comparators (31.39% median reduction against two GEMMs and 42.16% against BMM). Independent-input BMM was faster than two GEMMs in four of nine cases. Shared-input BMM was faster in two of nine. [Holdout samples](heldout.csv)

The largest sampled relative RMS differences from the two-GEMM baseline were 0.385% with BF16 and 0.049% with FP16. The largest sampled absolute difference was 0.2804. Against the features each layout actually produced, the worst scaled FP64 comparison error was 3.35 before and after replay. Warm invocations showed no additional bytes at the PyTorch allocator peak with the output buffers preallocated. [API check log](api-check.log)

## Nsight Systems

The bcsstk17 profiles used BF16, feature width 79, reduction width 192, seed 43, alignment 16 and the same E8 W4 consumer geometry. There were 128 SDDMM calls per trace. The independent-input route replaced two GEMM launches (25.92 µs median per launch) with one BMM launch (44.23 µs median). SDDMM medians were 37.79 and 37.89 µs, respectively. [Independent inputs, two GEMMs](independent-two-kernel.csv) · [Independent inputs, BMM](independent-batch-kernel.csv)

For shared input, two GEMMs took 23.20 µs median per launch. The zero-stride BMM took 39.38 µs median in one launch and the packed projection took 21.79 µs median in one launch. The consumer kernel medians were 34.05, 34.12 and 34.18 µs, respectively. The packed route has a different GEMM kernel name and output layout. These are medians from separate captures, with outliers present in the shared two-GEMM and BMM traces. [Shared input, two GEMMs](shared-two-kernel.csv) · [Shared input, BMM](shared-batch-kernel.csv) · [Shared input, packed](shared-fused-kernel.csv)

## Reuse the packed projection

```python
from torch_gpu_optimization.sparse.sddmm.sparse_qk_projection import (
    bind_project_qk,
    prepare_qk_projection,
    project_qk,
)

projection = prepare_qk_projection(query_weight, key_weight, alignment=16)
query, key = project_qk(hidden, projection)
```

For repeated capture or replay, allocate a contiguous `(hidden.shape[0], 2 * projection.block_width)` tensor matching the input's dtype and device. Pass it as `out` to `bind_project_qk`. The returned launcher overwrites the returned feature views on each call. Repack after changing the projection weights. The weights passed to `prepare_qk_projection` have shape `(input_width, feature_width)`.

## Reproduce

```bash
export PYTHONPATH="$PWD/src"
bench=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_projection_bench
python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_qk_projection_check
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --widths 79 257 --reductions 128 512 --seeds 43 83 --dtypes bf16 fp16 --minimum 64 --out primary.csv
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz} \
  --widths 17 127 383 --seeds 101 --dtypes bf16 --minimum 96 --reductions 192 --out heldout.csv
for pair in independent:two independent:batch shared:two shared:batch shared:fused; do
  family="${pair%%:*}"
  method="${pair#*:}"
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
    --cuda-graph-trace=node --sample=none -o "$family-$method" python -m "$bench" \
    --matrices "$matrix_dir/bcsstk17.tar.gz" --widths 79 --dtypes bf16 --seeds 43 --reductions 192 \
    --families "$family" --profile "$method-a16-e8w4"
  nsys stats --report cuda_gpu_kern_sum --format csv "$family-$method.nsys-rep"
done
```

CUDA Graph timing uses 32 calls per graph and nine interleaved rounds. Weight packing is a separate CUDA-event measurement, including GPU writes of the weights and padding. It does not measure total host setup. The feature and weight byte columns report backing allocation size. Packed weight bytes assume the packed tensor replaces the original weights, which can be released for fixed-weight inference. The warm allocator peak covers PyTorch allocations inside an invocation and excludes library allocations outside that allocator.

The independent API check compares both output views to separate analytic projections. For workload measurements, each layout is checked against FP64 SDDMM on up to 8,192 CSR entries using the features it produced. Variations relative to the two-GEMM baseline are recorded separately. Replay changes the projection inputs, poisons the intermediate and destination buffers, and rechecks against a fresh FP64 reference. [Environment](environment.txt) · [API checks](api-check.log)
