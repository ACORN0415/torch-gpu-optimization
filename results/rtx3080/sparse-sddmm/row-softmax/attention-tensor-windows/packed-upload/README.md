# Hybrid attention plan upload strategies

Three paths transfer the same plan. Separate uses the regular blocking copies. Packed stages the CPU tensors in one pageable byte buffer with 128-byte-aligned offsets and restores typed views from one CUDA storage. Queued uses separate non-blocking copies and one final synchronization. The plans all use 128-key tiles and the same compact-key option. bcsstk17 uses the four-warp shared grid for replay, and cage12 uses the existing two-path dispatch. Compare methods within each matrix.

RTX 3080 pooled medians. Three processes contribute 24 upload measurements, 24 graph batches and six full preparations per method and process. Upload includes staging, allocation, transfer, typed view creation and synchronization. Preparation also includes fresh CPU plan building. The Graph metric measures steady-state replay after upload.

| Mask | Phase measured | Separate | Packed | Queued |
| --- | --- | ---: | ---: | ---: |
| bcsstk17 | Upload (µs) | 342.75 | 328.12 | 235.67 |
| bcsstk17 | Preparation (ms) | 21.61 | 21.31 | 21.31 |
| bcsstk17 | Graph (µs) | 42.15 | 43.38 | 40.96 |
| cage12 | Upload (µs) | 1,274.08 | 2,898.90 | 1,041.68 |
| cage12 | Preparation (ms) | 66.25 | 67.12 | 66.23 |
| cage12 | Graph (µs) | 379.49 | 385.10 | 380.19 |

Queued upload was faster than separate blocking upload in all six process comparisons. Pooled upload latency fell 31.2% on bcsstk17 and 18.2% on cage12. The differences were small relative to total preparation. Packed upload added 20 bytes of requested storage on bcsstk17 and 284 on cage12 for alignment. Requested storage excludes CUDA allocator reservation. CUDA tensor values and attention output matched bit for bit. Graph timings include ordinary process variation and use the same attention logic.

Nsight Systems captured batches of 32 bcsstk17 uploads. Separate and queued each issued 192 host-to-device copies. Packed issued 32. The respective `cudaStreamSynchronize` counts within the capture were 192, zero and 32, and each batch ended with a device synchronization. These are batch capture counts, while the latencies above include a completion synchronization for each plan. [Transfer and API summaries](profile/)

Both options are explicit. Blocking separate copies remain the default.

```bash
for phase in 1 2 3; do
  for matrix in bcsstk17 cage12; do
    PYTHONPATH=src python results/rtx3080/sparse-sddmm/row-softmax/attention-tensor-windows/packed-upload/bench.py \
      --matrix "results/local/spmm-matrices/$matrix.tar.gz" --phase "$phase" \
      --out "results/local/attention-packed-upload-queued/$matrix-$phase"
  done
done
```
