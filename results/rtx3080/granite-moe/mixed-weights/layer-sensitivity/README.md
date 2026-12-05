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

Run `python -m torch_gpu_optimization.granite.benchmarks.granite_layer_sensitivity --model <model-directory> --corpus <parquet> --out <json>` with the pinned inputs. [Rankings and measurements](ranking.json) · [Per-token predictions](argmax.csv)

## Fresh-process confirmation and free-running output

Loading only the selected formats in fresh processes confirmed a 169.50 MiB reduction in allocator residency for both 12-layer masks. On a second separate 8,192-target window at offset 45,056, perplexity was 16.7922 for INT8, 16.7887 for even indices and 16.7907 for the ranked mask. Next-token argmax matched INT8 at 7,400 and 7,475 positions, respectively. The ranking's initial perplexity advantage over even selection did not recur.

On six fixed prompts of 128, 512 and 2,048 tokens, neither mask exactly matched the INT8 64-token greedy continuation on any prompt. The earliest divergence was the third generated token. The even and ranked masks had 148 and 187 positional matches out of 384, respectively, after allowing the outputs to continue freely. Perplexity similarity does not establish generation parity. Use the mask only as an explicit memory/quality tradeoff. No automatic mask selection was added.

Use `--eval-offset 45056 --eval-chunks 64` for the fresh-process quality comparison and `--long-greedy 64` for the six-prompt continuation check. [Fresh-process results](confirmation/) · [Greedy output token IDs](greedy/)
