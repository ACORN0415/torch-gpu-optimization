# Packed QKV projection into CSR attention on RTX 3080

[한국어](README.ko.md)

One BF16 GEMM projects a shared input into Q, K and V column blocks. The CSR attention operator reads each block through its own row stride. The stride is supported in Tensor Core windows, whole-row and online SIMT, parallel partial reductions, and the CSR SpMM fallback. Output accumulation and storage are FP32 for this benchmark.

| Mode | Projections | Staging copies |
|---|---:|---|
| `separate-qkv` | 3 | None |
| `packed-qkv-copy` | 1 | Q, K and V |
| `packed-qkv-copy-v` | 1 | V |
| `packed-qkv-direct` | 1 | None |

The packed modes share one padded weight matrix and use identical logical features. The V-only copy isolates the effect of reading V directly while leaving Q and K pitched. Packing and all projection buffers are prepared before timing. Packed modes may write more projection bytes than three exact-width GEMMs when the dimensions require padding. The CSV lists projection bytes and optional staging bytes separately. Incremental peak reports PyTorch tensor allocation during a warmed call and excludes these prepared buffers and allocator reservations.

The benchmark uses a reduction width of 192 and 16-element block alignment. It reports CUDA Graph event medians across nine shuffled rounds of 32 calls. Each route is checked against FP64 attention computed from its projected features. Packed projection features are also checked against three independent GEMMs before and after changing the shared input. Graph replay poisons the prepared buffers and final output to check that the updated input reaches every stage. The GPU check covered 56 attention and Graph cases plus 12 invalid inputs. An independent CPU Triton review compared 21 pitched and contiguous routes.

```sh
export PYTHONPATH="$PWD/src"
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_pitch_check
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench \
  --synthetic 512 2048 --widths 32 79 --value-widths 32 65 --seeds 57 83 \
  --qk-tiles 32 --minimum 96 --project-values --out /tmp/attention-qkv.csv
python -m torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_projection_bench \
  --matrices results/local/spmm-matrices/{email-Eu-core.txt.gz,ca-GrQc.txt.gz,wiki-Vote.txt.gz} \
  --widths 32 79 --value-widths 32 65 --seeds 57 83 --qk-tiles 32 --minimum 96 \
  --project-values --out /tmp/attention-qkv-public.csv
```

For synthetic fixtures of 512 and 2,048 rows, direct consumption was faster in 31 of 32 paired comparisons against V-only copying and in 32 of 32 against copying Q, K and V. Median reductions were 13.5% and 34.5%, respectively. Direct consumption was faster than three separate GEMMs in 31 of 32 pairs, with a median reduction of 45.3%. The slowest V-only comparison was the 2,048-row mixed case at QK width 79, V width 65 and seed 57. Its latency increased from 22.86 to 25.65 µs.

At the same shape with seed 83, mixed timings were 40.42 µs for separate GEMMs, 27.76 µs for copying all three, 20.19 µs for copying V only, and 18.35 µs for direct consumption. The direct path retained a 960 KiB packed projection buffer, removed the 260 KiB V staging buffer, and had the same 520 KiB warmed incremental peak as the V-copy mode. The exact-width separate projection buffers totaled 892 KiB.

On email-Eu-core, ca-GrQc and wiki-Vote, no mask formed a Tensor Core window at the tested minimum. Over 24 unique matrix, width and seed combinations, one split-request record per combination gives median reductions of 50.0% versus separate GEMMs, 47.0% versus all copies, and 17.4% versus a V-only copy. Each of those three comparisons improved in all 24 pairs. The raw CSV also retains the mixed-request records for the same SIMT runtime path. Two of those repeated V-only comparisons regressed, including 30.05 → 35.92 µs on email-Eu-core. A shared RTX 3080 was used throughout. Across the public benchmark, the highest normalized RMSE versus separate projection was 0.0000123 and the largest sample absolute difference was 0.000231.

Nsight Systems captured 128 calls per mode for the 2,048-row synthetic mixed case at QK width 79 and V width 65. Counts below are per call. All three packed modes used the same cuBLAS GEMM kernel family, with medians near 12.0 µs. With V-only copying, the copy had a 2.40 µs kernel median and the attention kernel took 7.94 µs. Direct consumption removed that copy and the attention kernel took 8.54 µs. In this trace the standalone odd-width GEMMs selected a different kernel with an 11.27 µs per-launch median.

| Mode | GEMM kernels | Copy kernels | Attention kernels |
|---|---:|---:|---:|
| Separate | 3 | 0 | 1 |
| All copies | 1 | 3 | 1 |
| V copy | 1 | 1 | 1 |
| Direct | 1 | 0 | 1 |

[Synthetic timings](synthetic.csv) · [Public timings](public.csv) · [Environment](environment.txt) · [Separate profile](separate-qkv-kernel.csv) · [All-copy profile](packed-qkv-copy-kernel.csv) · [V-copy profile](packed-qkv-copy-v-kernel.csv) · [Direct profile](packed-qkv-direct-kernel.csv)

The width-79, value-width-65 synthetic case was repeated in three independent processes using both seeds and both launch layouts. Direct consumption won all 12 V-only copy pairs. The earlier seed-57 mixed regression did not recur. In the three repeats the V-copy mode measured 22.67–22.70 µs and direct consumption measured 20.70–20.82 µs. [Repeat 1](repeat-1.csv) · [Repeat 2](repeat-2.csv) · [Repeat 3](repeat-3.csv)

[QKV alignment and BF16 precision follow-up](alignment/) · [한국어](alignment/README.ko.md)
