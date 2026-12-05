# Degree buckets for fused SDDMM and CSR softmax on RTX 3080

The degree plan packs nonempty row IDs into bands with smaller edge tiles. The bucketed path launches one kernel per occupied band. The active control uses the exact same packed row IDs, in the same order, but applies one maximum-degree tile to every active row. The original fused path uses one CTA per CSR row and skips work inside the kernel for empty rows. Its comparison with the active path includes row indirection and reordering as well as removal of empty-row CTAs.

All variants use identical K=64 BF16 features and return FP32 probabilities in the original edge order. The separate edge control uses the tuned 32-edge/two-warp dot followed by row softmax. The masks and normalization match the [prior fusion experiment](../). Medians below are in µs and pool 30 samples per method and clock across three independent processes. Eager measures synchronized wall time. Graph uses CUDA events. Plan preparation is measured separately.

| Matrix | Clock | Separate edge | Original fused | Active rows | Degree buckets |
|---|---|---:|---:|---:|---:|
| synthetic | graph-gpu | 14.85 | 14.46 | 14.63 | 17.37 |
| synthetic | eager-wall | 115.36 | 63.29 | 65.64 | 120.81 |
| cage12 | graph-gpu | 364.63 | 443.73 | 459.26 | 352.77 |
| cage12 | eager-wall | 359.65 | 427.05 | 443.93 | 353.33 |
| p2p-Gnutella31 | graph-gpu | 77.48 | 113.28 | 100.65 | 57.13 |
| p2p-Gnutella31 | eager-wall | 123.00 | 120.11 | 108.21 | 198.11 |

Degree buckets improved Graph latency by 3% on cage12 and 26% on Gnutella versus the tuned separate edge control. Gnutella eager latency increased by 61% versus that control. Cage12 uses four bucket launches and Gnutella six. The Gnutella schedule reduces the padded edge lanes for nonempty rows from 2,097,536 to 239,004, before accounting for active feature masks. These are logical tile lanes, not a hardware instruction count. The plan occupies 509 KiB for cage12 and 64 KiB for Gnutella and takes about 1.98 ms and 1.36 ms to prepare and transfer at the median.

The tuned methods passed FP64-reference checks. Separate GPU checks covered FP16, BF16 and FP32, empty rows, odd width, degree bucket boundaries and capture with modified inputs. The fallback and valid-CSR contract from the previous implementation remain unchanged.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --bucket-sweep --phase "$phase" \
    --out "results/local/sddmm-softmax-buckets/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_row_softmax_bench --bucket-sweep --matrix "$matrix" --phase "$phase" \
      --out "results/local/sddmm-softmax-buckets/$matrix-$phase"
  done
done
```

[Nsight Systems](profile/) recorded 32 eager calls per case on phase 7. Summing the kernels within each call and then taking the median gives 472.09 µs for cage12 active versus 364.80 µs bucketed, and 100.48 µs for Gnutella active versus 58.31 µs bucketed. The sums exclude gaps and host dispatch overhead. Each variant allocates only the probability output in the timed call. The row ID plan is persistent and reported separately.
