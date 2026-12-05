"""Measure single-kernel routing versus a stable CUDA sort and metadata kernel."""

import csv
from statistics import median

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward, prepare_route


def assert_route(ids, experts):
    expected = prepare_route(ids, experts, keep_assignments=True)
    actual = prepare_route(ids, experts, keep_assignments=True, kernel_sort=True)
    for first, second in zip(expected, actual):
        torch.testing.assert_close(first, second, rtol=0, atol=0, check_dtype=False)


def check():
    for tokens, top_k, experts in (
        (0, 1, 1), (17, 1, 1), (23, 3, 7), (128, 4, 32), (127, 4, 1024), (171, 3, 1024)
    ):
        ids = torch.randint(experts, (top_k, tokens), device="cuda", dtype=torch.int64).T
        assert_route(ids, experts)

    for dtype in (torch.float16, torch.bfloat16):
        a = torch.randn((31, 65), device="cuda", dtype=dtype) * 0.25
        w1 = torch.randn((7, 65, 126), device="cuda", dtype=dtype) * 0.25
        w2 = torch.randn((7, 63, 65), device="cuda", dtype=dtype) * 0.25
        ids = torch.randint(7, (31, 3), device="cuda", dtype=torch.int32)
        p = torch.rand((31, 3), device="cuda").softmax(1)
        args = (a, w1, w2, ids, p)
        for atomic in (False, True):
            options = dict(fused_swiglu=True, fused_combine=atomic)
            moe_forward(*args, **options, route_kernel_sort=True)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = moe_forward(*args, **options, route_kernel_sort=True)
            for _ in range(3):
                ids.add_(2).remainder_(7)
                p.copy_(p.roll(1, 1))
                graph.replay()
                torch.testing.assert_close(output, moe_forward(*args, **options), rtol=0.02, atol=0.003)
    print("Exact metadata checks and FP16/BF16 updated-route graph replay passed.", flush=True)


def graph_times(methods):
    captured = {}
    for name, method in methods.items():
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = method()
        captured[name] = (graph, output)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    samples = {name: [] for name in methods}
    names = tuple(methods)
    for repeat in range(9):
        shift = repeat % len(names)
        for name in names[shift:] + names[:shift]:
            start.record()
            for _ in range(25):
                captured[name][0].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / 25)
    return {name: median(values) for name, values in samples.items()}


@torch.no_grad()
def main():
    torch.manual_seed(79)
    check()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with open("moe-route.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("experts", "tokens", "top_k", "distribution", "scope", "method",
                         "wall_us", "peak_allocated_bytes", "graph_gpu_us"))
        for experts, tokens, top_k in ((8, 8, 2), (8, 32, 2), (16, 63, 4),
                                       (32, 128, 4), (32, 256, 4)):
            h, f = 256, 512
            a = torch.randn((tokens, h), device="cuda", dtype=torch.float16)
            w1 = (torch.randn((experts, 2 * f, h), device="cuda", dtype=a.dtype) * h**-0.5).transpose(-1, -2)
            w2 = (torch.randn((experts, h, f), device="cuda", dtype=a.dtype) * f**-0.5).transpose(-1, -2)
            probabilities = torch.rand((tokens, top_k), device="cuda").softmax(1)
            for skewed in (False, True):
                ids = torch.arange(tokens * top_k, device="cuda", dtype=torch.int32).reshape(tokens, top_k) % experts
                if skewed:
                    ids[:3 * tokens // 4] %= top_k
                assert_route(ids, experts)
                args = (a, w1, w2, ids, probabilities)
                for scope, methods in (
                    ("metadata", {
                        "torch-sort": lambda: prepare_route(ids, experts),
                        "triton-sort-option": lambda: prepare_route(ids, experts, kernel_sort=True),
                    }),
                    ("expert-forward", {
                        "torch-sort": lambda: moe_forward(*args, fused_swiglu=True),
                        "triton-sort-option": lambda: moe_forward(*args, fused_swiglu=True, route_kernel_sort=True),
                    }),
                ):
                    for method in methods.values():
                        for _ in range(3):
                            method()
                    wall_times = list(measure(methods))
                    graph = graph_times(methods)
                    for name, time_us, peak in wall_times:
                        record = (experts, tokens, top_k, "skewed" if skewed else "balanced",
                                  scope, name, round(time_us, 2), peak, round(graph[name], 2))
                        writer.writerow(record)
                        print(*record, flush=True)
                    sink.flush()


if __name__ == "__main__":
    main()
