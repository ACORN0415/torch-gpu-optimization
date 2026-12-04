# RTX 3080 Granite layer sensitivity for INT4 gate/up

The calibration scores one INT4 gate/up layer at a time against an all-INT8 model and averages its token NLL change across two 1,024-target windows. All down projections retain INT8. The target windows start after input offsets 24,576 and 28,672 and do not overlap the 8,192-target evaluation at offset 32,768.

| Plan | Packed weight savings vs. INT8 | Held-out perplexity |
|---|---:|---:|
| All INT8 | 0 MiB | 23.2751 |
| Even-index 12 | 169.50 MiB | 23.2680 |
| Ranked 8 | 113.00 MiB | 22.9662 |
| Ranked 12 | 169.50 MiB | 23.0876 |
| Ranked 16 | 226.00 MiB | 23.4972 |

The rankings are specific to the checkpoint and calibration windows. An individual layer change does not predict the interaction among quantized layers. Both formats are retained while screening, so savings here are packed weight bytes rather than allocated GPU residency.

Run `granite_layer_sensitivity.py --model <model-directory> --corpus <parquet> --out <json>` with the pinned inputs. [Rankings and measurements](ranking.json) · [Per-token predictions](argmax.csv)
