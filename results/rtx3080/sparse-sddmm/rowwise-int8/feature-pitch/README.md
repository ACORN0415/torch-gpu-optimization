# Aligned row strides and fused input packing for SDDMM

[한국어](README.ko.md)

The RTX 3080 benchmark keeps the same CSR mask, destination plan and logical feature width. An aligned view reserves each row to the next multiple of 16 elements. The kernels read only the logical width. Each input can carry its own stride.

The floating-point cases compare contiguous input, already-pitched input, two PyTorch copies into pitched workspace, and a single Triton copy for both matrices. The INT8 cases compare existing two-launch row quantization, one-launch quantization into the same contiguous storage, one-launch quantization directly into pitched workspace, and prequantized inputs with both layouts. The paired kernel processes several rows per CTA and uses the same row scales and round-to-nearest-even conversion as the existing quantizer.

## Primary comparison

Each route is the fastest measured setting for that condition, and table cells pool medians over FP16 and BF16 with two seeds each. Native FP16/BF16 includes the tested tail geometries in addition to the experimental kernel's feature tiles. Some native geometries use separate Tensor Core and SIMT launches. [Raw primary samples](primary.csv)

| Matrix | Width | Contiguous FP (µs) | Already pitched FP (µs) | Copy to pitch + FP (µs) | Dynamic INT8 original (µs) | Quantize + align (µs) |
|---|---:|---:|---:|---:|---:|---:|
| bcsstk17 | 79 | 40.00 | 32.58 | 44.83 | 80.52 | 46.92 |
| bcsstk17 | 257 | 79.38 | 69.59 | 106.30 | 166.23 | 131.82 |
| email-Eu-core | 79 | 10.06 | 6.85 | 9.14 | 17.90 | 10.22 |
| wiki-Vote | 79 | 27.70 | 20.39 | 31.32 | 69.01 | 37.54 |
| wiki-Vote | 257 | 40.29 | 48.42 | 76.76 | 137.32 | 91.99 |

Already-pitched FP was faster in all 12 width-79 conditions. Copying improved four width-79 cases on email-Eu-core and none at widths 128 or 257. Combining quantization and alignment was faster than the old dynamic INT8 route in all 36 primary conditions. It stayed slower than the fastest contiguous FP route in those conditions. At width 128 the row stride is already aligned, so the prepared layouts have the same shape and size.

At width 79 on bcsstk17, the two contiguous FP16 inputs occupy 3,467,784 bytes. The already-pitched FP16 pair occupies 3,511,680 bytes. The already-pitched INT8 codes plus row scales occupy 1,843,632 bytes, 46.8% below contiguous FP16. The dynamic pitched route keeps the original inputs and adds those 1,843,632 bytes of staging.

## Holdout

The BF16 holdout repeats each of four matrices at widths 17, 127 and 513 with normal and outlier feature values. At width 127, already-pitched FP was faster in 8/8 conditions. Quantize-and-align beat the original dynamic route in all 16 conditions at widths 17 and 127 and in 2/8 conditions at width 513. It regressed at width 513 on ca-GrQc, ca-AstroPh and p2p-Gnutella31. None of the 24 holdout conditions benefited from adding a floating-point copy to the fastest contiguous FP route. [Raw holdout samples](heldout.csv)

## Fixed-pitch control

This control uses the same two original matrices with FP16 features, two seeds and the best measured dynamic INT8 setting for each route. The middle column changes to one quantization launch while retaining the contiguous result. The last column also writes and consumes aligned feature rows. [Fixed-pitch samples](tight-control.csv)

| Matrix | Width | Two launches, contiguous (µs) | One launch, contiguous (µs) | One launch, aligned (µs) |
|---|---:|---:|---:|---:|
| bcsstk17 | 79 | 81.44 | 71.74 | 47.30 |
| bcsstk17 | 257 | 166.94 | 162.98 | 131.88 |
| email-Eu-core | 79 | 16.64 | 15.16 | 9.58 |
| email-Eu-core | 257 | 29.92 | 29.65 | 19.65 |

Independent review checked 12 CPU-interpreted cases with different A and B pitches, including mixed tiles, segments and flat edges. It also checked that copy writes left the padding untouched and that SM86 compilation used the same numerical conversion. The largest recorded scaled arithmetic errors in the two RTX 3080 sweeps were 14.16 for floating point and 0.91 for INT8, each against its matched FP64 inputs.

## Nsight Systems

On bcsstk17 at width 79, FP16 seed 13, the fixed one-grid SDDMM kernel took 55.46 µs with contiguous inputs and 37.41 µs with already-pitched inputs. The Triton copy variant added one 9.63 µs packing kernel per call. The original dynamic INT8 trace showed two quantizers per call with a pooled median of 15.84 µs each and a 55.91 µs SDDMM kernel. The quantize-and-align trace showed one 17.12 µs packing kernel and a 33.09 µs SDDMM kernel. These are individual kernel medians. The primary comparison also tests other launch geometries. [Contiguous FP](float-contiguous-kernel.csv) · [Pitched FP](float-pitched-kernel.csv) · [Copy](float-copy-4-kernel.csv) · [Original dynamic INT8](int8-quantize-original-k32-kernel.csv) · [Quantize and align](int8-quantize-align-8-k32-kernel.csv)

## Reproduce

```bash
export PYTHONPATH="$PWD/src"
bench=torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_int8_pitch_bench
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --features 79 128 257 --seeds 13 83 --dtypes fp16 bf16 --out primary.csv
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,ca-GrQc.txt.gz,ca-AstroPh.txt.gz,p2p-Gnutella31.txt.gz} \
  --features 17 127 513 --seeds 101 --dtypes bf16 --minimum 96 --distributions normal outliers --out heldout.csv
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,email-Eu-core.txt.gz} \
  --features 79 257 --seeds 13 83 --fused-tight-control --out tight-control.csv
for method in float-contiguous float-pitched float-copy-4 int8-quantize-original-k32 int8-quantize-align-8-k32; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
    --cuda-graph-trace=node --sample=none -o "$method" python -m "$bench" \
    --matrices "$matrix_dir/bcsstk17.tar.gz" --features 79 --seeds 13 --profile "$method"
  nsys stats --report cuda_gpu_kern_sum --format csv "$method.nsys-rep"
done
```

The CSVs record backing allocation bytes for persistent features and preallocated staging. The figures exclude common output storage, the CSR plan and allocator rounding. Prepared INT8 figures assume the original features can be released. For correctness, the benchmark verifies codes and scales against the separate quantizers, validates the full INT8 output across layouts, and checks up to 8,192 outputs against FP64. Dynamic and copy graphs are revalidated after changing source values and poisoning the corresponding staging buffers. The scaled INT8 arithmetic error is measured against FP64 applied to the same quantized inputs. [Environment and input hashes](environment.txt)
