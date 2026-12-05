# Direct pitched Q/K input for CSR attention

[한국어](README.ko.md)

CSR dot, softmax and attention now read query and key views with independent row strides, consecutive columns and non-overlapping rows. This also applies to the Tensor Core window path, the SIMT remainder and the oversized fallback. Values retain their contiguous layout. Attention reads the fused Q/K projection output directly as two views of one buffer.

The benchmark measures both Q/K projections and full CSR softmax(QK) × V, starting from the same hidden input, weights and V. **Packed + copy** and **packed direct** use the same one-GEMM projection and buffer. The copy route moves Q and K to two contiguous staging buffers. **Separate** uses two GEMMs and contiguous outputs. For every condition, each route selects the fastest measured QK tile and split or mixed launch option. CUDA Graph timing uses nine interleaved rounds with 32 calls per graph.

## Primary comparison

Each value is the median across two seeds on RTX 3080 with BF16 and value width 64. These masks used the SIMT route at the chosen window-planning cutoff. [Primary samples](primary.csv)

| Matrix | Q/K width | Separate (µs) | Packed + copy (µs) | Packed direct (µs) |
|---|---:|---:|---:|---:|
| bcsstk17 | 79 | 448.77 | 437.54 | 224.04 |
| bcsstk17 | 127 | 466.50 | 466.83 | 226.29 |
| email-Eu-core | 79 | 55.20 | 51.91 | 26.98 |
| email-Eu-core | 127 | 55.45 | 52.30 | 28.85 |
| wiki-Vote | 79 | 215.00 | 210.83 | 110.63 |
| wiki-Vote | 127 | 224.30 | 217.15 | 124.60 |

Direct reads were faster than copying in 12 of 12 matched conditions. The median paired reduction was 48.03%. Direct reads were also faster than the separate-GEMM route in 12 of 12, with a median paired reduction of 49.59%.

## Mixed Tensor Core and SIMT

The deterministic 4,096-row fixture alternates dense 16-row windows with irregular rows. At cutoff 128 there are 65,536 Tensor Core edges and 6,143 SIMT edges. Direct reads led packing with copies in all four tested conditions, with a 31.26% median paired latency reduction. [Mixed samples](mixed.csv)

| Q/K width | Separate (µs) | Packed + copy (µs) | Packed direct (µs) |
|---|---:|---:|---:|
| 79 | 31.25 | 29.68 | 20.98 |
| 127 | 32.23 | 33.48 | 22.47 |

## Holdout and correctness

BF16 holdout uses widths 33 and 128, value width 32, cutoff 96 and QK tile 32. Direct reads beat copies in six of six conditions, with a median paired reduction of 39.81%. They beat the separate-GEMM workflow in all six, with a median reduction of 32.13%. The initial ca-AstroPh width-33 run did not finish in the diagnostic window and was replaced by ca-GrQc. A different held-out compilation on p2p-Gnutella31 exceeded a minute in the Triton CUDA compilation stage but completed. Warm graph timing excludes compilation. [Holdout samples](heldout.csv)

The CUDA check passed 42 execution and changed-input Graph cases across FP16, BF16 and FP32, plus seven invalid input checks. The independent review also checked 18 pitched-vs-contiguous cases bitwise through the CPU interpreter. The largest sampled relative RMS difference from separate GEMMs was 0.215% across the benchmark comparisons. The FP64 check uses the features produced by each route and tests storage layouts independently of GEMM rounding.

## Nsight Systems and storage

The fixed BF16 width-79 profiles used QK tile 32 and the mixed-launch option. On real bcsstk17, the packed and copied route emitted two copy kernels per call, with a pooled median of 7.36 µs per copy. The SIMT attention kernel median fell from 428.69 to 213.65 µs when reading the packed views directly. The projection kernel medians were 25.12 and 25.01 µs. The copy route needed 3,467,784 additional bytes of contiguous Q/K staging for this case. [Separate](separate-kernel.csv) · [Packed with copies](packed-copy-kernel.csv) · [Packed direct](packed-direct-kernel.csv)

On the synthetic mixed fixture, the mixed attention kernel itself went from 14.16 to 9.92 µs. The copied route again emitted two copy kernels per call, with a pooled median of 3.55 µs. The direct routes had zero copy kernels and both kinds of capture had zero recorded CUDA memcpy activities. [Mixed with copies](mixed-packed-copy-kernel.csv) · [Mixed direct](mixed-packed-direct-kernel.csv) · [Node counts](profile-node-counts.csv)

## Reproduce

```bash
export PYTHONPATH="$PWD/src"
bench=torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,email-Eu-core.txt.gz,wiki-Vote.txt.gz} \
  --widths 79 127 --value-widths 64 --seeds 57 83 --out primary.csv
python -m "$bench" --matrices "$matrix_dir"/{bcsstk17.tar.gz,ca-GrQc.txt.gz,p2p-Gnutella31.txt.gz} \
  --widths 33 128 --value-widths 32 --seeds 101 --minimum 96 --qk-tiles 32 --out heldout.csv
python -m "$bench" --synthetic 4096 --widths 79 127 --value-widths 64 --seeds 57 83 --out mixed.csv
for mode in separate packed-copy packed-direct; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
    --cuda-graph-trace=node --sample=none -o "$mode" python -m "$bench" \
    --matrices "$matrix_dir/bcsstk17.tar.gz" --widths 79 --value-widths 64 --seeds 57 \
    --qk-tiles 32 --profile "$mode-k32-mixed"
  nsys stats --report cuda_gpu_kern_sum --format csv "$mode.nsys-rep"
done
for mode in packed-copy packed-direct; do
  nsys profile --capture-range=cudaProfilerApi --capture-range-end=stop --trace=cuda \
    --cuda-graph-trace=node --sample=none -o "mixed-$mode" python -m "$bench" \
    --synthetic 4096 --widths 79 --value-widths 64 --seeds 57 --qk-tiles 32 --profile "$mode-k32-mixed"
  nsys stats --report cuda_gpu_kern_sum --format csv "mixed-$mode.nsys-rep"
done
```

The timed graphs reuse the packed weights. Storage records the actual Q/K backing bytes and any contiguous staging bytes. Common source inputs, V, weights and CSR plan are outside these columns. PyTorch incremental peak is measured with the feature buffers already allocated. Each real and synthetic case checks up to 64 sampled rows against FP64, and repeats that check after changing the input, zeroing the validity of the old results with NaNs, and replaying the graph. The standalone test also covers mixed windows, packed short rows, online softmax, parallel edge tiles, explicit edge slots, the oversized fallback, and invalid layouts. [Environment](environment.txt) · [CUDA checks](check.log)
