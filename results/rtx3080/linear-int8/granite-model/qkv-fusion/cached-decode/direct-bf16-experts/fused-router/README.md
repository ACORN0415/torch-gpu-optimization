# Fused expert selection and BF16 routing probabilities

Both modes use the same Granite checkpoint, BF16 router projection, direct expert reads, fused SwiGLU, weighted down projection and fused expert sum. The candidate runs top-k selection and FP32 softmax in one Triton kernel after the BF16 projection, returning INT64 expert IDs and BF16 probabilities. It uses lower expert IDs to break equal-score ties. The reference is the original PyTorch routing operator sequence. The fusion assumes finite BF16 scores and is opt-in.

Each mode has 18 decode blocks from three held-out WikiText prompts in one warmed process. The two paths run in alternating orders. Each block executes 16 forced tokens after a 512-token prefix. The reported time is synchronized elapsed time divided by 16.

| Router path | Median ms/token | Decode peak MiB | CUDA launches per 16-token trace |
|---|---:|---:|---:|
| Separate selection, softmax and casts | 21.27 | 2510.48 | 6,784 |
| Fused selection and softmax | 20.09 | 2510.48 | 5,248 |

The paired latency reduction was 5.6%. Nsight Systems recorded 384 fused router launches in 16 steps, with 1,536 fewer CUDA launches overall. Peak is the PyTorch allocator high-water mark.

All 51 end-to-end BF16 logits comparisons matched bitwise. An untimed probe on the reference model supplied identical input scores to both selectors for 1,152 routing calls. Expert membership and corresponding BF16 probabilities matched in all calls. Order differed in 69 calls, and nine calls had a tie at the selected cutoff. Membership can differ on other tied inputs. The direct tests cover signed zero, padded expert counts and nonzero cutoff ties. [Routing comparison CSV](router-agreement.csv)

Use the direct expert benchmark from the parent report with `--fuse-expert-gate --fuse-expert-down-weight --fuse-expert-sum --paired-experts --paired-router`. Add `--fuse-expert-router` for standalone profiling. Run `python -m torch_gpu_optimization.granite.checks.granite_router_check` and `granite_router_model_check.py` for the direct tests and route probe.

[Router projection fused into the same top-k and softmax kernel](fused-projection/)
