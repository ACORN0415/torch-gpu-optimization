# SmoothQuant activation fusion on RTX 3080

The experiment uses [SmoothQuant](https://arxiv.org/abs/2211.10438v7) with alpha 0.5 and per-row INT8 activation and per-output-channel INT8 weight scales. It obtains channel factors from 128 synthetic calibration rows with the first four channels amplified 32×. The held-out rows are generated independently. Fixed outliers repeat those channels. Shifted outliers amplify four disjoint channels. The normalized projection error is measured against bias-free BF16.

Median relative L2 error across three seeds. Each range spans the four shapes.

| Held-out input | Plain INT8 | SmoothQuant INT8 |
|---|---:|---:|
| Normal | 1.21–1.26% | 2.21–2.31% |
| Fixed outliers | 7.71–8.57% | 2.11–2.15% |
| Shifted outliers | 7.04–8.46% | 7.52–8.87% |

The materialized control casts to FP32 and multiplies by the inverse channel factors before invoking the same quantizer and GEMM. The fused quantizer applies the factors in registers. The paths returned identical outputs for all tested inputs.

Pooled CUDA Graph medians in µs from 15 samples per shape, timed on held-out fixed-outlier inputs. Calibration and static weight preparation are outside timing.

| M | BF16 | Plain INT8 | Fused SmoothQuant | Materialized SmoothQuant |
|---|---:|---:|---:|---:|
| 1 | 69.80 | 47.28 | 48.47 | 52.31 |
| 16 | 105.05 | 48.38 | 48.30 | 53.76 |
| 128 | 183.81 | 69.37 | 70.13 | 79.62 |
| 512 | 1376.51 | 410.45 | 419.76 | 488.28 |

At M=512, fused and materialized eager medians were 429.29 and 493.13 µs. PyTorch-managed incremental peak allocation was 15.75 versus 18.00 MiB. Nsight Systems records two kernels per fused call and four per materialized call. Resident channel factors add 18 KiB for K=4608. Outputs and intermediate allocation are measured per call, separate from static weights and factors. These experiments use synthetic projections.

Run a fresh phase with `.venv/bin/python -m torch_gpu_optimization.linear.benchmarks.linear_int8_smooth_bench --phase 1 --out results/local/linear-int8-smooth/run-1`.
