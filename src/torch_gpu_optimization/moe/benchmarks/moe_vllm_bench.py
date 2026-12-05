"""Compare routed MoE kernels with vLLM 0.34.0 in the same GPU environment."""

import csv
from statistics import median

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.benchmarks.moe_forward_bench import separate


def graph_times(methods, expected):
    graphs = {}
    for name, method in methods.items():
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                out = method()
        except RuntimeError as error:
            print(name, "graph capture unavailable:", str(error).splitlines()[0], flush=True)
            continue
        graph.replay()
        torch.testing.assert_close(out, expected, rtol=0.02, atol=0.007)
        graphs[name] = (graph, out)

    samples = {name: [] for name in graphs}
    names = list(graphs)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for repeat in range(7):
        shift = repeat % len(names) if names else 0
        for name in names[shift:] + names[:shift]:
            graph, _ = graphs[name]
            start.record()
            for _ in range(20):
                graph.replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / 20)
    return {name: median(values) for name, values in samples.items()}


@torch.no_grad()
def main():
    import vllm
    from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

    torch.manual_seed(41)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(vllm.__version__, torch.__version__, triton.__version__, torch.cuda.get_device_name(), flush=True)
    with open("moe-vllm.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("experts", "tokens", "hidden", "intermediate", "top_k", "distribution",
                         "method", "wall_us", "peak_allocated_bytes", "graph_gpu_us"))
        for e, tokens, h, f, k in ((8, 32, 128, 256, 2), (16, 256, 256, 512, 2),
                                    (8, 1024, 512, 1024, 4), (32, 2048, 768, 1536, 4)):
            a = torch.randn(tokens, h, device="cuda", dtype=torch.float16)
            w1 = torch.randn(e, 2 * f, h, device="cuda", dtype=a.dtype) * h**-0.5
            w2 = torch.randn(e, h, f, device="cuda", dtype=a.dtype) * f**-0.5
            w1_view, w2_view = w1.transpose(-1, -2), w2.transpose(-1, -2)
            p = torch.rand(tokens, k, device="cuda").softmax(1)
            for distribution in ("balanced", "skewed"):
                ids = torch.arange(tokens * k, device="cuda", dtype=torch.int32).reshape(tokens, k) % e
                if distribution == "skewed":
                    ids[:3 * tokens // 4] %= k
                methods = {
                    "vllm-triton": lambda: fused_experts(a, w1, w2, p, ids),
                    "project-swiglu-epilogue": lambda: moe_forward(
                        a, w1_view, w2_view, ids, p, fused_swiglu=True),
                }
                expected = separate(a, w1_view, w2_view, ids, p)
                for method in methods.values():
                    for _ in range(3):
                        torch.testing.assert_close(method(), expected, rtol=0.02, atol=0.007)
                timings = list(measure(methods))
                graphs = graph_times(methods, expected)
                for name, wall, peak in timings:
                    gpu = round(graphs[name], 2) if name in graphs else ""
                    row = (e, tokens, h, f, k, distribution, name, round(wall, 2), peak, gpu)
                    writer.writerow(row)
                    print(*row, flush=True)
                file.flush()


if __name__ == "__main__":
    main()
