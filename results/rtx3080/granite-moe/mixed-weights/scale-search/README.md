# INT4 scale search on RTX 3080

The offline scale search picks the lowest squared weight reconstruction error per quantization group among the original absmax scale and nine nearby candidates. Packing, scale shape, inference kernel and bytes are identical. Synthetic reconstruction error decreased in FP16, BF16 and FP32 for groups 32, 64 and 128; zero groups kept scale 1 and reconstructed as zero.

The Granite runs used INT4 group 64 for gate/up and INT8 for down, with INT4 on either all 24 or the 12 even-index layers. Perplexity is from 8,192 WikiText targets after offset 45,056. Greedy matches compare six independent 64-token continuations with all INT8.

| Configuration | Resident MiB | Perplexity | Whole continuations matching | Positional matches |
|---|---:|---:|---:|---:|
| All INT8 | 1,400.01 | 16.7922 | 6/6 | 384/384 |
| All gate/up INT4, absmax | 1,061.01 | 17.3319 | 0/6 | 135/384 |
| All gate/up INT4, MSE | 1,061.01 | 17.2772 | 0/6 | 171/384 |
| Even gate/up INT4, absmax | 1,230.51 | 16.7887 | 0/6 | 148/384 |
| Even gate/up INT4, MSE | 1,230.51 | 16.8335 | 1/6 | 139/384 |

Lower weight reconstruction error did not consistently improve model perplexity or greedy agreement. Absmax remains the default. Use `python -m torch_gpu_optimization.granite.benchmarks.granite_model_bench --mode int4-up --int4-scale-method mse --eval-offset 45056 --eval-chunks 64 --long-greedy 64` to reproduce with the pinned model and corpus.

[Model predictions](argmax.csv) · [All-gate/up MSE timing and generation](all-mse.json) · [Packing checks](weights.log)

The same search reduced reconstruction MSE by 13.34–13.68% on six samples from the pinned Granite checkpoint (gate/up and down, four experts each, at layers 0, 12, and 23). [Checkpoint weight reconstruction](checkpoint-weights.csv)

## Activation-weighted scale search

A follow-up used the all-INT8 model to accumulate each routed channel's squared activation weighted by squared routing probability. It gathered statistics from two disjoint 1,024-token calibration windows at offsets 24,576 and 28,672. Importance weights are used during scale selection and are discarded before inference. All three candidate packers used INT4 group 64 on the same 12 even-index gate/up projections. Down and the other layers retained INT8.

| Scale method | PPL at offset 53,248 | PPL at offset 61,440 |
|---|---:|---:|
| All INT8 control | 21.0377 | 22.4278 |
| INT4 absmax | 20.9958 | 22.6643 |
| INT4 unweighted MSE | 21.0036 | 22.6825 |
| INT4 activation-weighted MSE | 21.0539 | 22.7588 |

Each evaluation contains 8,192 targets outside calibration. The activation-weighted method increased perplexity versus absmax in both windows. Reconstruction-error and routing-aware weights did not establish an improvement in model quality. The validation suite checks the corresponding reconstruction objectives, unchanged layout, zero and invalid importance inputs, mixed modes and changed-route graph replay.

Run `python -m torch_gpu_optimization.granite.benchmarks.granite_activation_scales --model <model-directory> --corpus <parquet> --out <json>` with the pinned inputs. [Evaluation and predictions](activation-weighted/) · [Regression output](activation-weighted/weighted-check.log)
