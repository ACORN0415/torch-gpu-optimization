# Choosing Tensor Core tile density for SDDMM on RTX 3080

This experiment varies the minimum number of sampled entries per nominal 16 × 16 tile across 8, 16, 32, 64 and 128. Both natural coordinates and bipartite RCM are tested. Each Tensor Core tile computes a full dot-product tile, including unsampled lanes, and stores only sampled destinations. Remaining edges go to a BF16 SIMT kernel. The direct SIMT control uses the same original CSR, BF16 inputs of width 128 and FP32 outputs. The [reordering study](../reordered-tiles/) describes the public matrices and the RCM plan. Density-aware assignment is motivated by [Libra](https://arxiv.org/html/2506.22714v2).

The synthetic mask in this sweep differs from the earlier full-block fixture. It permutes feature rows and columns around 16 × 16 components with 32, 64, 128 and 256 samples each. All thresholds and methods within a run see the same mask and features. A partial boundary tile still has nominal capacity 256 for the purposes of calculating fill below.

Three processes contributed 66 samples per method and clock. Latencies are medians in µs. Graph uses GPU events and eager uses synchronized wall time. Dense edges count the sampled outputs covered by Tensor Core tiles, and fill is dense edges divided by nominal tile capacity, reported as a percentage. Preparation includes CPU plan building and GPU transfer, plus one RCM computation for each hypothetical RCM plan. Plan sizes and errors are in the raw records.

| Mask | Schedule | Dense tiles | Dense edges | Dense fill (%) | Graph | Eager |
|---|---|---:|---:|---:|---:|---:|
| synthetic | SIMT | 0 | 0 | – | 12.46 | 60.52 |
| synthetic | natural 8 | 0 | 0 | – | 12.20 | 59.40 |
| synthetic | natural 16 | 0 | 0 | – | 12.76 | 59.15 |
| synthetic | natural 32 | 0 | 0 | – | 12.42 | 59.04 |
| synthetic | natural 64 | 0 | 0 | – | 12.59 | 58.89 |
| synthetic | Natural 128 | 0 | 0 | – | 12.42 | 59.00 |
| synthetic | rcm 8 | 256 | 30720 | 46.9 | 11.31 | 52.30 |
| synthetic | rcm 16 | 256 | 30720 | 46.9 | 10.07 | 51.63 |
| synthetic | rcm 32 | 256 | 30720 | 46.9 | 10.41 | 51.30 |
| synthetic | rcm 64 | 192 | 28672 | 58.3 | 12.41 | 90.20 |
| synthetic | RCM 128 | 128 | 24576 | 75.0 | 12.50 | 88.20 |
| cage12 | SIMT | 0 | 0 | – | 400.60 | 409.58 |
| cage12 | natural 8 | 107176 | 1694852 | 6.2 | 925.35 | 935.57 |
| cage12 | natural 16 | 56283 | 1146324 | 8.0 | 671.27 | 681.23 |
| cage12 | natural 32 | 6853 | 296168 | 16.9 | 518.31 | 527.50 |
| cage12 | natural 64 | 131 | 8434 | 25.1 | 475.78 | 485.17 |
| cage12 | Natural 128 | 0 | 0 | – | 400.51 | 410.45 |
| cage12 | rcm 8 | 81899 | 1433782 | 6.8 | 895.62 | 906.18 |
| cage12 | rcm 16 | 26767 | 842532 | 12.3 | 588.28 | 598.74 |
| cage12 | rcm 32 | 8821 | 460948 | 20.4 | 542.55 | 560.58 |
| cage12 | rcm 64 | 1470 | 107909 | 28.7 | 490.41 | 501.25 |
| cage12 | RCM 128 | 0 | 0 | – | 400.04 | 408.85 |
| p2p-Gnutella31 | SIMT | 0 | 0 | – | 42.50 | 63.17 |
| p2p-Gnutella31 | natural 8 | 1032 | 9606 | 3.6 | 55.38 | 91.28 |
| p2p-Gnutella31 | natural 16 | 18 | 288 | 6.2 | 46.51 | 91.44 |
| p2p-Gnutella31 | natural 32 | 0 | 0 | – | 42.36 | 62.29 |
| p2p-Gnutella31 | natural 64 | 0 | 0 | – | 42.58 | 61.08 |
| p2p-Gnutella31 | Natural 128 | 0 | 0 | – | 42.36 | 61.92 |
| p2p-Gnutella31 | rcm 8 | 4899 | 72183 | 5.8 | 81.41 | 93.52 |
| p2p-Gnutella31 | rcm 16 | 3383 | 55005 | 6.4 | 74.15 | 91.92 |
| p2p-Gnutella31 | rcm 32 | 0 | 0 | – | 42.45 | 62.91 |
| p2p-Gnutella31 | rcm 64 | 0 | 0 | – | 42.50 | 61.11 |
| p2p-Gnutella31 | RCM 128 | 0 | 0 | – | 42.58 | 61.55 |

The synthetic RCM configurations at 8, 16 and 32 selected the same tiles. Their median differences do not establish a preference between those thresholds. Compared with direct SIMT, the fastest observed Graph median fell about 19%, with one Tensor Core kernel and no SIMT tail. The more restrictive synthetic RCM configurations left an extra tail launch, which increased eager latency.

No hybrid configuration with a nonempty Tensor Core assignment beat direct SIMT on either public matrix. At the mildest tested cage12 conversion, natural threshold 64, only 8,434 of 2,032,536 edges moved to Tensor Cores. The Graph median rose about 19%. Gnutella RCM threshold 16 assigned 55,005 of 147,892 edges to tiles with 6.4% average fill, and Graph latency rose about 74%. The original threshold remains unchanged.

[Nsight Systems summaries](profile/) capture 32 calls per configuration on phase 7. The synthetic SIMT and RCM-32 kernel medians were 7.33 µs and 3.90 µs respectively. On cage12, the direct SIMT median was 427.23 µs. Natural-64 ran a 4.54 µs Tensor Core kernel and a 492.82 µs SIMT tail, which dominated the GPU time. This trace does not isolate the effect of tail address order versus scattered writes. All runs passed against an FP64 reference at absolute and relative tolerances of 2e-5.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --density-sweep --phase "$phase" \
    --out "results/local/sddmm-density/synthetic-$phase"
  for matrix in cage12.tar.gz p2p-Gnutella31.txt.gz; do
    python -m torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench --density-sweep --matrix "$matrix" --phase "$phase" \
      --out "results/local/sddmm-density/$matrix-$phase"
  done
done
```
