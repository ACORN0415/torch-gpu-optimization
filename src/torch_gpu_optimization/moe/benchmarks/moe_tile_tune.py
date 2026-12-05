"""Tune MoE projection tiles on one shape and validate on unseen token counts."""

import argparse
import csv
from functools import partial

import torch
from triton.runtime.errors import OutOfResources

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.benchmarks.moe_forward_bench import separate
from torch_gpu_optimization.moe.benchmarks.moe_vllm_bench import graph_times


TILES = (
    (64, 128, 32, 4, 3),
    (32, 128, 32, 4, 3),
    (32, 64, 32, 4, 3),
    (64, 64, 32, 4, 3),
    (64, 128, 64, 4, 2),
    (32, 128, 64, 4, 2),
    (64, 256, 32, 8, 3),
    (32, 256, 32, 8, 3),
    (128, 64, 32, 4, 3),
    (128, 128, 32, 8, 2),
)


def config(tile):
    return dict(zip(("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages"), tile))


def workload(tokens, w1, w2, skewed, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    experts, _, hidden = w1.shape
    top_k = 4
    a = torch.randn((tokens, hidden), device="cuda", dtype=torch.float16, generator=generator)
    ids = torch.arange(tokens * top_k, device="cuda", dtype=torch.int32).reshape(tokens, top_k) % experts
    if skewed:
        ids[:3 * tokens // 4] %= top_k
    p = torch.rand((tokens, top_k), device="cuda", generator=generator).softmax(1)
    return a, w1.transpose(-1, -2), w2.transpose(-1, -2), ids, p


def trial_methods(args, expected, pairs):
    methods = {}
    for up, down in pairs:
        name = str((up, down))
        method = partial(moe_forward, *args, fused_swiglu=True, config=config(up), down_config=config(down))
        try:
            actual = method()
        except OutOfResources as error:
            print(name, "skipped:", error, flush=True)
            continue
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.007)
        methods[name] = method
    scores = graph_times(methods, expected)
    return [(up, down, scores[str((up, down))]) for up, down in pairs if str((up, down)) in scores]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-only", action="store_true", help="Run without the vLLM baseline.")
    options = parser.parse_args()
    if not options.project_only:
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    torch.manual_seed(61)
    torch.backends.cuda.matmul.allow_tf32 = False
    experts, h, f = 32, 768, 1536
    w1 = torch.randn((experts, 2 * f, h), device="cuda", dtype=torch.float16) * h**-0.5
    w2 = torch.randn((experts, h, f), device="cuda", dtype=torch.float16) * f**-0.5
    args = workload(2048, w1, w2, False, 17)
    expected = separate(*args)
    default = TILES[0]
    with open("moe-tile-sweep.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("stage", "up_tile", "down_tile", "graph_gpu_us"))
        print("Tuning workload: 2048 tokens, 32 experts, balanced top-4", flush=True)
        up_sweep = trial_methods(args, expected, [(up, default) for up in TILES])
        for up, down, gpu in up_sweep:
            writer.writerow(("up", up, down, round(gpu, 2)))
            print("up", up, down, round(gpu, 2), flush=True)
        # Jointly evaluate the three best first-projection tiles with every down tile.
        best_up = [up for up, _, _ in sorted(up_sweep, key=lambda row: row[2])[:3]]
        joint = trial_methods(args, expected, [(up, down) for up in best_up for down in TILES])
        for up, down, gpu in joint:
            writer.writerow(("joint", up, down, round(gpu, 2)))
            print("joint", up, down, round(gpu, 2), flush=True)
        chosen_up, chosen_down, gpu = min(joint, key=lambda row: row[2])
        print("Selected tiles:", chosen_up, chosen_down, round(gpu, 2), flush=True)

    with open("moe-tile-validation.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("tokens", "distribution", "sample", "method", "wall_us", "peak_allocated_bytes", "graph_gpu_us"))
        for tokens in (1792, 2048, 2304):
            for skewed in (False, True):
                for sample in (1, 2, 3):
                    args = workload(tokens, w1, w2, skewed, 100 + sample)
                    a, _, _, ids, p = args
                    expected = separate(*args)
                    methods = {
                        "project-default": lambda: moe_forward(*args, fused_swiglu=True),
                        "project-tuned": lambda: moe_forward(*args, fused_swiglu=True,
                                                            config=config(chosen_up), down_config=config(chosen_down)),
                    }
                    if not options.project_only:
                        methods = {"vllm-default": lambda: fused_experts(a, w1, w2, p, ids), **methods}
                    for method in methods.values():
                        for _ in range(3):
                            torch.testing.assert_close(method(), expected, rtol=0.02, atol=0.007)
                    timings = list(measure(methods))
                    graphs = graph_times(methods, expected)
                    for name, wall, peak in timings:
                        record = (tokens, "skewed" if skewed else "balanced", sample,
                                  name, round(wall, 2), peak, round(graphs[name], 2))
                        writer.writerow(record)
                        print(*record, flush=True)
                    sink.flush()


if __name__ == "__main__":
    main()
