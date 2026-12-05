"""Validate and benchmark fused top-k routing on matched MoE forward paths."""

import csv

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.benchmarks.moe_route_bench import graph_times
from torch_gpu_optimization.moe.moe_router import fused_topk_softmax, moe_forward_from_logits


GRAPH_CALLS = 16


def graph_batch(method):
    def run():
        for _ in range(GRAPH_CALLS):
            result = method()
        return result
    return run


def torch_router(logits, top_k):
    values, ids = logits.float().topk(top_k, dim=1)
    return ids.to(torch.int32), values.softmax(1)


def check():
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        for tokens, experts, top_k in ((0, 1, 1), (5, 1, 1), (19, 13, 3), (7, 127, 5), (9, 1024, 16)):
            logits = torch.randint(-8, 9, (experts, tokens), device="cuda").to(dtype).T
            expected_values, expected_ids = logits.float().sort(dim=1, descending=True, stable=True)
            ids, probabilities = fused_topk_softmax(logits, top_k)
            torch.testing.assert_close(ids, expected_ids[:, :top_k].int(), rtol=0, atol=0)
            torch.testing.assert_close(probabilities, expected_values[:, :top_k].softmax(1),
                                       rtol=2e-6, atol=1e-7)
    logits = torch.randn(17, 11, device="cuda")
    fused_topk_softmax(logits, 3)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        ids, probabilities = fused_topk_softmax(logits, 3)
    for _ in range(3):
        logits.copy_(torch.randn_like(logits))
        graph.replay()
        expected_ids, expected_p = torch_router(logits, 3)
        torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
        torch.testing.assert_close(probabilities, expected_p, rtol=2e-6, atol=1e-7)
    print("Stable ties, odd dimensions, FP16/BF16/FP32 and graph replay passed.", flush=True)


@torch.no_grad()
def main():
    torch.manual_seed(113)
    check()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with open("moe-router.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("experts", "tokens", "top_k", "scope", "method",
                         "wall_us", "peak_allocated_bytes", "graph_gpu_us"))
        for e, tokens, k in ((8, 8, 2), (32, 32, 2), (64, 128, 4), (128, 256, 4)):
            h, f = 256, 512
            a = torch.randn((tokens, h), device="cuda", dtype=torch.float16)
            w1 = (torch.randn((e, 2 * f, h), device="cuda", dtype=a.dtype) * h**-0.5).transpose(-1, -2)
            w2 = (torch.randn((e, h, f), device="cuda", dtype=a.dtype) * f**-0.5).transpose(-1, -2)
            logits = torch.randn((tokens, e), device="cuda")
            options = dict(fused_swiglu=True, route_kernel_sort=True)
            for scope, methods in (
                ("router", {
                    "torch": lambda: torch_router(logits, k),
                    "triton": lambda: fused_topk_softmax(logits, k),
                }),
                ("expert-forward", {
                    "torch": lambda: moe_forward(a, w1, w2, *torch_router(logits, k), **options),
                    "triton": lambda: moe_forward_from_logits(a, w1, w2, logits, k, **options),
                }),
            ):
                expected = methods["torch"]()
                for _ in range(3):
                    torch.testing.assert_close(methods["triton"](), expected, rtol=0.003, atol=0.001)
                timings = list(measure(methods))
                graph = graph_times({name: graph_batch(method) for name, method in methods.items()})
                for name, wall, peak in timings:
                    row = (e, tokens, k, scope, name, round(wall, 2), peak,
                           round(graph[name] / GRAPH_CALLS, 2))
                    writer.writerow(row)
                    print(*row, flush=True)
                sink.flush()


if __name__ == "__main__":
    main()
