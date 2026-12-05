# RTX 3080 INT4 gate/up tile sweep

Gate/up uses packed INT4 group 64, down uses the default INT8 tile, and activations use FP16. The synthetic runs compare balanced and skewed routes. Granite was tested in three fresh processes with four prompts per length and five rotated timings per condition. The full prefill ends at the first-token logits.

At 512 tokens, the gate/up tile (M,N,K)=(32,64,64), four warps, two stages and GROUP_M=1 reduced the median paired prefill latency by 4.89% and won 11/12 pairs. The per-process median reductions were 3.65%, 5.34%, and 5.84%. The same tile had mixed 128-token results and lost at 2,048 tokens. All compared first-token logits were identical to the default mixed-precision path.

[Graph samples](synthetic.csv) · [Granite run 1](real-1/latency.csv) · [Run 2](real-2/latency.csv) · [Run 3](real-3/latency.csv)

## Held-out prompts

On four new WikiText prompts per length in each of three processes, the 32×64×64 tile's 512-token median paired improvement fell to 1.69%, with one process regressing. The 32×128×64 gate/up tile, with four warps, two stages and GROUP_M=1, improved 512-token prefill medians in every process in both sets (3.30% initial and 1.86% held-out median paired reduction). Held-out 768-token latency was 2.77% lower. The mixed-path first-token logits matched throughout. The unchanged auto control used the default tile here. The comparison supports the 32×128×64 tile as an explicit candidate at 512 tokens.

The [held-out CSVs](held-out/) include five rotated intervals per condition and metadata for each fresh process. Reproduce with `python -m torch_gpu_optimization.granite.benchmarks.granite_prefill_tiles_bench --stage real --int4-up --lengths 384 512 768 --offsets 2048 6144 10240 14336 --tiles tile-32x64x64 tile-9` and the pinned model and corpus.
