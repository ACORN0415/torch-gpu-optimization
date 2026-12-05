"""Benchmark workspace-bounded ordered output combination against the full and atomic paths."""

import csv

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.moe_quantization import pack_int4_expert_weights, quantize_expert_weights
from torch_gpu_optimization.moe.benchmarks.moe_route_bench import graph_times
from torch_gpu_optimization.moe.benchmarks.moe_router_bench import GRAPH_CALLS, graph_batch


def check():
    for dtype, quant in ((torch.float16, "fp"), (torch.bfloat16, "fp"),
                         (torch.float16, "int8"), (torch.float16, "int4")):
        a = torch.randn(19, 135, device="cuda", dtype=dtype) * 0.2
        w1 = torch.randn(7, 135, 142, device="cuda", dtype=dtype) * 0.2
        w2 = torch.randn(7, 71, 135, device="cuda", dtype=dtype) * 0.2
        ids = torch.randint(7, (19, 3), device="cuda", dtype=torch.int32)
        p = torch.rand(19, 3, device="cuda").softmax(1)
        options = dict(fused_swiglu=True, route_kernel_sort=True)
        if quant == "int8":
            w1, s1 = quantize_expert_weights(w1)
            w2, s2 = quantize_expert_weights(w2)
            options["weight_scales"] = (s1, s2)
        if quant == "int4":
            w1, s1 = pack_int4_expert_weights(w1)
            w2, s2 = pack_int4_expert_weights(w2)
            options.update(weight_scales=(s1, s2), int4_group=64)
        args = (a, w1, w2, ids, p)
        moe_forward(*args, **options, combine_chunk_cols=48)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = moe_forward(*args, **options, combine_chunk_cols=48)
        for _ in range(3):
            ids.add_(1).remainder_(7)
            p.copy_(p.roll(1, 1))
            graph.replay()
            torch.testing.assert_close(actual, moe_forward(*args, **options), rtol=0.003, atol=0.002)
        previous = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            first = moe_forward(*args, **options, combine_chunk_cols=48)
            second = moe_forward(*args, **options, combine_chunk_cols=48)
            torch.testing.assert_close(first, second, rtol=0, atol=0)
        finally:
            torch.use_deterministic_algorithms(previous)
    print("FP16/BF16 and INT8/INT4 checks, odd column tails, graph replay and determinism passed.", flush=True)


@torch.no_grad()
def main():
    torch.manual_seed(509)
    torch.backends.cuda.matmul.allow_tf32 = False
    check()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with open("moe-chunked-combine.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("experts", "tokens", "hidden", "intermediate", "top_k", "routing",
                         "method", "wall_us", "peak_temp_bytes", "graph_gpu_us"))
        for e, tokens, h, f, k in ((8, 64, 512, 256, 2), (32, 256, 1024, 256, 4),
                                    (32, 1024, 1024, 256, 8)):
            a = torch.randn(tokens, h, device="cuda", dtype=torch.float16)
            w1 = (torch.randn(e, 2 * f, h, device="cuda", dtype=a.dtype) * h**-0.5).transpose(-1, -2)
            w2 = (torch.randn(e, h, f, device="cuda", dtype=a.dtype) * f**-0.5).transpose(-1, -2)
            p = torch.rand(tokens, k, device="cuda").softmax(1)
            for skew in (False, True):
                ids = torch.arange(tokens * k, device="cuda", dtype=torch.int32).reshape(tokens, k) % e
                if skew:
                    ids[:3 * tokens // 4] %= k
                args = (a, w1, w2, ids, p)
                opts = dict(fused_swiglu=True, route_kernel_sort=True)
                methods = {
                    "ordered": lambda: moe_forward(*args, **opts),
                    "atomic": lambda: moe_forward(*args, **opts, fused_combine=True),
                    "chunk-128": lambda: moe_forward(*args, **opts, combine_chunk_cols=128),
                    "chunk-256": lambda: moe_forward(*args, **opts, combine_chunk_cols=256),
                    "chunk-512": lambda: moe_forward(*args, **opts, combine_chunk_cols=512),
                }
                expected = methods["ordered"]()
                for fn in methods.values():
                    for _ in range(3):
                        torch.testing.assert_close(fn(), expected, rtol=0.003, atol=0.002)
                wall = list(measure(methods))
                graph = graph_times({name: graph_batch(fn) for name, fn in methods.items()})
                for name, elapsed, peak in wall:
                    row = (e, tokens, h, f, k, "skewed" if skew else "balanced", name,
                           round(elapsed, 2), peak, round(graph[name] / GRAPH_CALLS, 2))
                    writer.writerow(row)
                    print(*row, flush=True)
                sink.flush()


if __name__ == "__main__":
    main()
