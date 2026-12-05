"""Tune W8A16 expert tiles for short token batches and validate on held-out sizes."""

import argparse
import csv
from functools import partial
from importlib.metadata import version
from statistics import geometric_mean

import torch
from triton.runtime.errors import OutOfResources

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.moe_quantization import quantize_expert_weights
from torch_gpu_optimization.moe.benchmarks.moe_route_bench import graph_times
from torch_gpu_optimization.moe.benchmarks.moe_router_bench import GRAPH_CALLS, graph_batch


RTX3080_TILE = (16, 128, 64, 4, 2, 1)
TILES = (
    (64, 128, 32, 4, 3, 8),
    (16, 64, 32, 2, 3, 1),
    (16, 128, 32, 2, 3, 1),
    (16, 128, 32, 4, 3, 1),
    RTX3080_TILE,
    (16, 256, 32, 4, 3, 1),
    (16, 256, 64, 4, 2, 1),
    (32, 64, 32, 2, 3, 1),
    (32, 128, 32, 4, 3, 1),
    (32, 128, 64, 4, 2, 1),
    (32, 256, 32, 4, 3, 1),
    (32, 128, 32, 4, 3, 8),
)


def config(tile):
    return dict(zip(("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_warps", "num_stages", "GROUP_M"), tile))


def inputs(tokens, top_k, skew, seed, experts, hidden):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.randn(tokens, hidden, device="cuda", dtype=torch.float16, generator=generator)
    ids = torch.arange(tokens * top_k, device="cuda", dtype=torch.int32).reshape(tokens, top_k) % experts
    if skew:
        ids[:3 * tokens // 4] %= top_k
    p = torch.rand(tokens, top_k, device="cuda", generator=generator).softmax(1)
    return a, ids, p


def score_candidates(workloads, pairs, q1, q2, scales):
    samples = {}
    for routing, (a, ids, p) in workloads.items():
        kwargs = dict(fused_swiglu=True, route_kernel_sort=True, weight_scales=scales)
        expected = moe_forward(a, q1, q2, ids, p, **kwargs)
        methods = {}
        for up, down in pairs:
            name = str((up, down))
            method = partial(moe_forward, a, q1, q2, ids, p, **kwargs,
                             config=config(up), down_config=config(down))
            try:
                actual = method()
            except OutOfResources as error:
                print(name, "skipped:", error, flush=True)
                continue
            torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.006)
            methods[name] = graph_batch(method)
        samples[routing] = graph_times(methods)
        print(f"{routing}: measured {len(samples[routing])}/{len(pairs)} tile pairs", flush=True)
    for up, down in pairs:
        name = str((up, down))
        if all(name in s for s in samples.values()):
            yield up, down, tuple(s[name] / GRAPH_CALLS for s in samples.values())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-only", action="store_true", help="Run without the vLLM baseline.")
    parser.add_argument("--compare-rtx3080-tiles", action="store_true",
                        help="Validate the archived RTX 3080 configuration alongside the newly selected tiles.")
    args = parser.parse_args()
    torch.manual_seed(401)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    experts, hidden, intermediate = 32, 512, 1024
    w1 = (torch.randn(experts, 2 * intermediate, hidden, device="cuda", dtype=torch.float16)
          * hidden**-0.5).transpose(-1, -2)
    w2 = (torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.float16)
          * intermediate**-0.5).transpose(-1, -2)
    q1, s1 = quantize_expert_weights(w1)
    q2, s2 = quantize_expert_weights(w2)
    del w1, w2
    scales = (s1, s2)
    if not args.project_only:
        from vllm.model_executor.layers.fused_moe.config import int8_w8a16_moe_quant_config
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

        print("vLLM", version("vllm"), flush=True)
        q1_vllm, q2_vllm = q1.transpose(-1, -2), q2.transpose(-1, -2)
        quant = int8_w8a16_moe_quant_config(*scales)
    workloads = {name: inputs(64, 2, skew, 12, experts, hidden)
                 for name, skew in (("balanced", False), ("skewed", True))}
    default = TILES[0]
    with open("moe-int8-tile-sweep.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("stage", "up_tile", "down_tile", "balanced_graph_us", "skewed_graph_us"))
        print("Tuning: 64 tokens, 32 experts, top-2; balanced and skewed", flush=True)
        up_sweep = list(score_candidates(workloads, [(up, default) for up in TILES], q1, q2, scales))
        top_up = [up for up, _, _ in sorted(up_sweep, key=lambda row: geometric_mean(row[2]))[:2]]
        print("Top first-projection tiles:", top_up, flush=True)
        joint = list(score_candidates(workloads, [(up, down) for up in top_up for down in TILES],
                                      q1, q2, scales))
        for stage, rows in (("up", up_sweep), ("joint", joint)):
            for up, down, times in rows:
                record = (stage, up, down, *(round(t, 2) for t in times))
                writer.writerow(record)
                print(*record, flush=True)
        chosen_up, chosen_down, chosen_time = min(joint, key=lambda row: geometric_mean(row[2]))
        print("Selected:", chosen_up, chosen_down, chosen_time, flush=True)

    with open("moe-int8-tile-validation.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("tokens", "top_k", "routing", "sample", "method",
                         "wall_us", "peak_temp_bytes", "graph_gpu_us"))
        for tokens, k in ((32, 2), (64, 2), (96, 2), (256, 4)):
            for skew in (False, True):
                for sample in (1, 2, 3):
                    a, ids, p = inputs(tokens, k, skew, 60 + sample, experts, hidden)
                    kwargs = dict(fused_swiglu=True, route_kernel_sort=True, weight_scales=scales)
                    methods = {
                        "project-default": lambda: moe_forward(a, q1, q2, ids, p, **kwargs),
                        "project-tuned": lambda: moe_forward(
                            a, q1, q2, ids, p, **kwargs, config=config(chosen_up), down_config=config(chosen_down)),
                    }
                    if args.compare_rtx3080_tiles:
                        methods["project-rtx3080"] = lambda: moe_forward(
                            a, q1, q2, ids, p, **kwargs,
                            config=config(RTX3080_TILE), down_config=config(RTX3080_TILE))
                    if not args.project_only:
                        methods = {
                            "vllm-default": lambda: fused_experts(a, q1_vllm, q2_vllm, p, ids, quant_config=quant),
                            **methods,
                        }
                    expected = methods["project-default"]()
                    for fn in methods.values():
                        for _ in range(3):
                            torch.testing.assert_close(fn(), expected, rtol=0.025, atol=0.006)
                    wall = list(measure(methods))
                    graph = graph_times({name: graph_batch(fn) for name, fn in methods.items()})
                    for name, elapsed, peak in wall:
                        record = (tokens, k, "skewed" if skew else "balanced", sample, name,
                                  round(elapsed, 2), peak, round(graph[name] / GRAPH_CALLS, 2))
                        writer.writerow(record)
                        print(*record, flush=True)
                    sink.flush()


if __name__ == "__main__":
    main()
