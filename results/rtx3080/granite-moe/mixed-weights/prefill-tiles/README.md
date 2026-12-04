# RTX 3080 INT4 gate/up tile sweep

Gate/up uses packed INT4 group 64, down uses the default INT8 tile, and activations use FP16. The synthetic runs compare balanced and skewed routes. Granite was tested in three fresh processes with four prompts per length and five rotated timings per condition. The full prefill ends at the first-token logits.

At 512 tokens, the gate/up tile (M,N,K)=(32,64,64), four warps, two stages and GROUP_M=1 reduced the median paired prefill latency by 4.89% and won 11/12 pairs. The per-process median reductions were 3.65%, 5.34%, and 5.84%. The same tile had mixed 128-token results and lost at 2,048 tokens. All compared first-token logits were identical to the default mixed-precision path.

[Graph samples](synthetic.csv) · [Granite run 1](real-1/latency.csv) · [Run 2](real-2/latency.csv) · [Run 3](real-3/latency.csv)
