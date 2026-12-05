# Fixed-order FP32 linear with register upcast on RTX 3080

[한국어](README.ko.md)

FP32 activations multiply FP16 or BF16 weights that widen in registers. Each CTA accumulates a fixed contiguous K interval using Triton `input_precision="ieee"`. A second kernel adds partials in ascending interval order. The output is FP32. The split depends on K and the explicit interval size, and the tile geometry is fixed. This follows the fused-upcast and fixed-reduction design studied for cross-architecture inference reproducibility. [Cooper et al., 2026](https://arxiv.org/abs/2609.25624) · [Yang et al., 2026](https://arxiv.org/abs/2609.11356)

The benchmark compares four paths with the same stored low-precision inputs and FP32 output:

- **Fused IEEE** reads the stored weights and converts them inside the partial kernel.
- **Copy then IEEE** materializes FP32 weights into a reusable buffer each call, then runs the same IEEE partials and reducer.
- **PyTorch cached** uses an FP32 copy created once before timing.
- **PyTorch cast** materializes the FP32 weight tensor on each call.

Both PyTorch paths disable TF32. Their FP32 reduction order can differ from the fixed Triton order. The reported extra bytes exclude the common original inputs and caller output. Additional resident bytes cover reusable FP32 copies and split scratch. Temporary bytes measure new PyTorch allocations in one warmed call.

The benchmarks check a sample of output columns against independently accumulated FP64 and compare the full fused and copy-then-IEEE output bit for bit. They check the first row against evaluating that row alone and repeat the check after changing activations during Graph replay. The focused GPU check also changes the low-precision weight input during replay and validates pitched inputs, empty shapes, and flattened CUDA grids. An independent SM86/SM89 offline compile and disassembly found FP32 FFMA and no Tensor Core MMA for the fixed partial kernel. The output digest column provides a runtime comparison for a separate RTX 4090 run.

The optional aligned layout and its SM86 interior-tile benchmark are documented in the [aligned packed weight results](aligned-interior/README.md).

[The RTX 3080 CTA grid order study](cta-order/README.md) compares four index mappings at fixed arithmetic and scratch size.

[The SM86 short-K policy](short-k/README.md) reduces latency for tightly packed weights that fit in one K span.

## RTX 3080 results

The six shapes, two weight types and three seeds produced 36 original conditions. A separate run repeated 18 conditions at 4,096×4,096 weights. The fused path beat the copy-then-IEEE path in all 54 cases on both clocks. Median paired Graph time fell **27.69%** in the main suite and **26.20%** in the repeat. Median synchronized eager time fell **25.12%** and **28.83%**, respectively. Both PyTorch cuBLAS paths were faster than fused IEEE in every tested condition.

| BF16 weights, M=1 and N=K=4,096 | Graph median (µs) | Extra resident | Temporary allocation |
| --- | ---: | ---: | ---: |
| Fused IEEE | 394.53 | 128 KiB | 0 |
| Copy then IEEE | 548.06 | 64 MiB + 128 KiB | 0 |
| PyTorch cached | 94.91 | 64 MiB | 0 |
| PyTorch cast | 265.41 | 0 | 64 MiB |

Each timing in the table is the median of three seed medians in the main suite. The 18 repeated fused-output hashes matched the main suite. PyTorch defers to cuBLAS without enforcing this experiment's K splitting or addition order. [Paired summary](summary.csv) · [Main observations](fixed-k512.csv) · [Repeat observations](repeat-k512.csv) · [Correctness](correctness.txt)

At BF16 1×4,096×4,096, the captured IEEE partial kernels had medians of 405.623 µs with fused conversion and 404.704 µs after materializing the weights. The copy consumed another 148.998 µs in the materialized IEEE path. Each summary contains 32 Graph calls. [Nsight kernel summaries](profile/)

## Reproduce

Run from the repository root with the [source environment](../../../README.md#repository-layout):

```bash
python -m torch_gpu_optimization.linear.checks.linear_ieee_check
module=torch_gpu_optimization.linear.benchmarks.linear_ieee_bench
python -m "$module" --shapes 1x1024x1024 4x2048x2051 17x1024x1024 1x4096x4096 8x4096x4096 32x4096x4096 \
  --dtypes fp16 bf16 --seeds 1 2 3 --out fixed-k512.csv
python -m "$module" --shapes 1x4096x4096 8x4096x4096 32x4096x4096 --dtypes fp16 bf16 --seeds 1 2 3 \
  --order-seed 719 --out repeat-k512.csv
```

For a profile, use `--shapes 1x4096x4096 --dtypes bf16 --seeds 1 --profile fused-ieee` in place of the output arguments. Nsight Systems captures the CUDA profiler API range with CUDA Graph node tracing. The other choices are `copy-ieee`, `torch-cached` and `torch-cast`.

[Packed K-by-N weights](packed-weights/)

[Matched CUTLASS SIMT comparison and tiled policy](cutlass-simt/)
