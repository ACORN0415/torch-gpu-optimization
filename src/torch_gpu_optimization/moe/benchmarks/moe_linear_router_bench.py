"""Compare fused router projection and top-k against two separate kernels."""

import csv

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.benchmarks.moe_route_bench import graph_times
from torch_gpu_optimization.moe.moe_router import fused_linear_topk, fused_topk_softmax
from torch_gpu_optimization.moe.benchmarks.moe_router_bench import GRAPH_CALLS, graph_batch


def expected_route(a, projection, top_k):
    rounded = (a.float() @ projection.float()).to(a.dtype).float()
    scores, ids = rounded.sort(dim=1, descending=True, stable=True)
    return ids[:, :top_k].int(), scores[:, :top_k].softmax(1)


def check():
    for dtype in (torch.float16, torch.bfloat16):
        for tokens, hidden, experts, top_k in ((0, 5, 1, 1), (1, 5, 1, 1), (17, 65, 13, 3), (19, 81, 127, 5)):
            a = torch.randn(tokens, hidden, device="cuda", dtype=dtype)
            w = torch.randn(experts, hidden, device="cuda", dtype=dtype).T
            torch.testing.assert_close(fused_linear_topk(a, w, top_k), expected_route(a, w, top_k),
                                       rtol=0.002, atol=0.0001)
            w.zero_()
            torch.testing.assert_close(fused_linear_topk(a, w, top_k), expected_route(a, w, top_k),
                                       rtol=0, atol=0)

    a = torch.randn(19, 65, device="cuda", dtype=torch.float16)
    w = torch.randn(65, 11, device="cuda", dtype=torch.float16)
    fused_linear_topk(a, w, 3)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fused_linear_topk(a, w, 3)
    for _ in range(3):
        a.copy_(torch.randn_like(a))
        graph.replay()
        torch.testing.assert_close(outputs, expected_route(a, w, 3), rtol=0.002, atol=0.0001)
    print("FP16/BF16 projection reference, stable ties, tails, and changing-input graph replay passed.", flush=True)


@torch.no_grad()
def main():
    torch.manual_seed(121)
    torch.backends.cuda.matmul.allow_tf32 = False
    check()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with open("moe-linear-router.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("experts", "tokens", "hidden", "top_k", "scope", "method",
                         "wall_us", "peak_allocated_bytes", "graph_gpu_us"))
        for experts, tokens, h, k in ((8, 8, 128, 2), (32, 32, 256, 2),
                                      (64, 128, 512, 4), (128, 256, 512, 4)):
            f = h * 2
            a = torch.randn((tokens, h), device="cuda", dtype=torch.float16)
            projection = (torch.randn((experts, h), device="cuda", dtype=a.dtype) * h**-0.5).T
            w1 = (torch.randn((experts, 2 * f, h), device="cuda", dtype=a.dtype) * h**-0.5).transpose(-1, -2)
            w2 = (torch.randn((experts, h, f), device="cuda", dtype=a.dtype) * f**-0.5).transpose(-1, -2)
            route_methods = {
                "separate": lambda: fused_topk_softmax(a @ projection, k),
                "fused": lambda: fused_linear_topk(a, projection, k),
            }
            options = dict(fused_swiglu=True, route_kernel_sort=True)
            forward_methods = {
                "separate": lambda: moe_forward(a, w1, w2, *route_methods["separate"](), **options),
                "fused": lambda: moe_forward(a, w1, w2, *route_methods["fused"](), **options),
            }
            for scope, methods in (("project-and-route", route_methods), ("expert-forward", forward_methods)):
                expected = methods["separate"]()
                for _ in range(3):
                    torch.testing.assert_close(methods["fused"](), expected, rtol=0.003, atol=0.001)
                wall_times = list(measure(methods))
                graph = graph_times({name: graph_batch(method) for name, method in methods.items()})
                for name, wall, peak in wall_times:
                    row = (experts, tokens, h, k, scope, name, round(wall, 2), peak,
                           round(graph[name] / GRAPH_CALLS, 2))
                    writer.writerow(row)
                    print(*row, flush=True)
                sink.flush()


if __name__ == "__main__":
    main()
