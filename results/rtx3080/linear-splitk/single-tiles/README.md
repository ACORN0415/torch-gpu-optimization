# Single-launch linear tile sweep on RTX 3080

This experiment widens the K tile from 32 to 64 and narrows the output tile from 64 to 32 or 16. Narrower output tiles expose additional CTAs while preserving one accumulator per output tile and avoiding the Split-K workspace and reduction kernel. The one-launch candidates use the same FP16 or BF16 inputs, 16-row tile and four warps. Split-K controls use the default 64-column, K=32 tile. PyTorch uses `torch.nn.functional.linear` with reduced-precision reductions disabled.

Three independent processes contributed 33 samples per cell. Medians are in µs. Each row selects the lowest Graph median from the six one-launch Triton configurations and independently the lowest Graph median from the four Split-K controls. Eager columns use the same selected single-launch tile. `n32-d64` means 32 output columns and a 64-deep K tile.

| Dtype | M × N × K | Single tile | Graph PyTorch | Graph default tile | Graph best split | Graph best single | Eager PyTorch | Eager selected single |
|---|---|---|---:|---:|---:|---:|---:|---:|
| bfloat16 | 1 × 65 × 4099 | n16-d64 | 11.18 | 55.21 | 13.13 | 34.56 | 31.15 | 57.08 |
| bfloat16 | 1 × 512 × 4096 | n16-d64 | 12.71 | 25.34 | 11.43 | 15.27 | 23.30 | 55.82 |
| bfloat16 | 4 × 1024 × 8192 | n16-d64 | 31.40 | 76.80 | 30.55 | 40.45 | 41.12 | 62.16 |
| bfloat16 | 16 × 2048 × 4096 | n32-d64 | 43.09 | 41.47 | 32.34 | 30.63 | 45.92 | 56.03 |
| bfloat16 | 16 × 4096 × 4096 | n32-d64 | 55.98 | 61.53 | 58.62 | 51.80 | 60.11 | 59.07 |
| bfloat16 | 32 × 4096 × 4096 | n64-d64 | 56.06 | 64.09 | 60.59 | 53.16 | 61.58 | 60.74 |
| float16 | 1 × 65 × 4099 | n16-d64 | 11.52 | 55.38 | 12.62 | 34.73 | 30.42 | 54.62 |
| float16 | 1 × 512 × 4096 | n16-d64 | 13.31 | 28.42 | 12.71 | 16.21 | 24.27 | 54.33 |
| float16 | 4 × 1024 × 8192 | n16-d64 | 31.40 | 80.55 | 30.38 | 43.85 | 40.47 | 56.60 |
| float16 | 16 × 2048 × 4096 | n32-d64 | 40.26 | 41.56 | 31.57 | 29.87 | 47.27 | 57.03 |
| float16 | 16 × 4096 × 4096 | n32-d64 | 56.75 | 63.32 | 56.66 | 52.14 | 63.15 | 64.47 |
| float16 | 32 × 4096 × 4096 | n64-d64 | 57.09 | 63.57 | 60.42 | 53.07 | 64.42 | 64.66 |

At M=16, N=2048, K=4096, 32 output columns and K=64 lowered Graph latency by 26–29% versus PyTorch and 5% versus the fastest tested Split-K control. The path requires no explicit FP32 partial workspace. Eager latency for that shape remained 21–22% above PyTorch. The largest observed eager improvement in the sweep was 2.8% for BF16 at M=16, N=4096, K=4096 and 64 output columns with K=64. The selected variants come from the same data used to report the gains.

All timed outputs passed against an FP64 reference rounded to the output dtype. Each custom path reproduced its output exactly on immediate repetition. Odd N and K were included, and a separate replay check covered narrow tiles with eight splits and modified data. The existing defaults remain unchanged.

```sh
for phase in 1 2 3; do
  python -m torch_gpu_optimization.linear.benchmarks.linear_splitk_bench --single-tiles --phase "$phase" \
    --out "results/local/linear-single-tiles/run-$phase"
done
```

[Nsight Systems profiles](profile/) show 32 FP16 calls at M=16, N=2048, K=4096. PyTorch and the selected single-launch tile each launched one kernel per call, with medians of 43.87 µs and 28.88 µs. Four-way Split-K launched two kernels per call with medians of 28.28 µs and 2.18 µs.
