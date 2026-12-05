# RTX 3080 INT4 group scaling after dot

The experimental path unpacks signed INT4 codes, computes one FP32 dot per input group, and scales that dot before adding it to the accumulator. The existing path scales each unpacked weight, rounds it to the activation dtype, and then computes the dot. The experiment uses the same packed weights and requires one quantization group per K tile. In the full Granite benchmark only gate/up uses this path; down remains INT8.

## Matched, interleaved prefill

Three fresh processes measured four prompts per length on a shared RTX 3080, rotating the order of all conditions. Values are median paired latency reductions (negative is slower).

| Gate/up tile and comparison | 512 tokens | 2,048 tokens |
|---|---:|---:|
| 64×128×64 post-dot vs. before-dot, stage 3 and group M=8 | 20.35% | 22.58% |
| 32×128×64 post-dot vs. before-dot, stage 2 and group M=1 | −1.69% | 0.54% |
| 64×128×64 post-dot vs. existing default | −34.39% | −36.61% |
| 32×128×64 post-dot vs. existing default | 1.05% | −0.67% |

The large gain against the matched 64×128×64 control does not carry over against the existing default or already tuned 32×128×64 path. The initial prompts gave a similar result for the tuned tile at 2,048 tokens (0.87% reduction). The experiment remains opt-in.

## Full-model quality

With K=64 fixed, the two paths used the same 1,061.07 MiB resident allocation and generated the same output for the single 12-token greedy prompt. Next-token choices matched at 8,131 of 8,192 positions. Perplexity was 21.6655 before-dot and 21.6553 after-dot; logits are not bit-identical. The independent FP32 dequantized reference, FP16/BF16, SwiGLU and changed-route graph replay passed. Existing grouped GEMM, INT4, W8A8 and GEMV regressions also passed.

Run `python -m torch_gpu_optimization.granite.benchmarks.granite_prefill_tiles_bench --stage real --int4-up --lengths 512 2048 --offsets 2048 6144 10240 14336 --tiles tile-9 tile-9-post tile-full-k64 tile-full-k64-post` using the pinned inputs. To reproduce the quality comparison use `python -m torch_gpu_optimization.granite.benchmarks.granite_model_bench --mode int4-up --int4-up-block-k 64 --eval-offset 53248 --eval-chunks 64 --prefill-lengths 128 512 2048` with and without `--int4-up-scale-after-dot`.

[Rotated timings](interleaved/) · [Predictions](argmax.csv) · [Regression output](correctness.log)
