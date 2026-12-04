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

Lower weight reconstruction error did not consistently improve model perplexity or greedy agreement. Absmax remains the default. Use `granite_model_bench.py --mode int4-up --int4-scale-method mse --eval-offset 45056 --eval-chunks 64 --long-greedy 64` to reproduce with the pinned model and corpus.

[Model predictions](argmax.csv) · [All-gate/up MSE timing and generation](all-mse.json) · [Packing checks](weights.log)
