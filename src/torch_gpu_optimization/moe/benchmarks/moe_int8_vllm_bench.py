"""Compare the same channel-wise INT8 expert weights in two MoE runtimes."""

import csv
import importlib.metadata

import torch
from vllm.model_executor.layers.fused_moe.config import int8_w8a16_moe_quant_config
from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.moe_quantization import quantize_expert_weights
from torch_gpu_optimization.moe.benchmarks.moe_route_bench import graph_times
from torch_gpu_optimization.moe.benchmarks.moe_router_bench import GRAPH_CALLS, graph_batch


@torch.no_grad()
def main():
    torch.manual_seed(297)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    print(importlib.metadata.version("vllm"), torch.__version__, torch.cuda.get_device_name(), flush=True)
    with open("moe-int8-vllm.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("experts", "tokens", "hidden", "intermediate", "top_k", "routing",
                         "method", "wall_us", "temp_peak_bytes", "graph_gpu_us", "weight_bytes",
                         "relative_l2_vs_project_same_dtype"))
        for experts, tokens, h, f, k in (
            (8, 32, 256, 512, 2), (32, 64, 512, 1024, 2),
            (32, 256, 512, 1024, 4), (32, 1024, 768, 1536, 4),
        ):
            a = torch.randn(tokens, h, device="cuda", dtype=torch.float16)
            w1 = torch.randn(experts, 2 * f, h, device="cuda", dtype=a.dtype) * h**-0.5
            w2 = torch.randn(experts, h, f, device="cuda", dtype=a.dtype) * f**-0.5
            q1, s1 = quantize_expert_weights(w1.transpose(-1, -2))
            q2, s2 = quantize_expert_weights(w2.transpose(-1, -2))
            q1_vllm, q2_vllm = q1.transpose(-1, -2), q2.transpose(-1, -2)
            quant = int8_w8a16_moe_quant_config(s1, s2)
            weights_fp16 = sum(w.numel() * w.element_size() for w in (w1, w2))
            weights_int8 = sum(w.numel() * w.element_size() for w in (q1, q2, s1, s2))
            p = torch.rand(tokens, k, device="cuda").softmax(1)
            for routing in ("balanced", "skewed"):
                ids = torch.arange(tokens * k, device="cuda", dtype=torch.int32).reshape(tokens, k) % experts
                if routing == "skewed":
                    ids[:3 * tokens // 4] %= k
                options = dict(fused_swiglu=True, route_kernel_sort=True)
                methods = {
                    "vllm-fp16": lambda: fused_experts(a, w1, w2, p, ids),
                    "project-fp16": lambda: moe_forward(
                        a, w1.transpose(-1, -2), w2.transpose(-1, -2), ids, p, **options),
                    "vllm-int8": lambda: fused_experts(a, q1_vllm, q2_vllm, p, ids, quant_config=quant),
                    "project-int8": lambda: moe_forward(a, q1, q2, ids, p, weight_scales=(s1, s2), **options),
                }
                ref = {dtype: methods[f"project-{dtype}"]() for dtype in ("fp16", "int8")}
                errors = {}
                for name, fn in methods.items():
                    dtype = name.split("-")[-1]
                    for _ in range(3):
                        actual = fn()
                    torch.testing.assert_close(actual, ref[dtype], rtol=0.025, atol=0.006)
                    errors[name] = ((actual.float() - ref[dtype].float()).norm() / ref[dtype].float().norm()).item()
                wall = list(measure(methods))
                graph = graph_times({name: graph_batch(fn) for name, fn in methods.items()})
                for name, elapsed, peak in wall:
                    row = (experts, tokens, h, f, k, routing, name, round(elapsed, 2), peak,
                           round(graph[name] / GRAPH_CALLS, 2), weights_int8 if name.endswith("int8") else weights_fp16,
                           errors[name])
                    writer.writerow(row)
                    print(*row, flush=True)
                sink.flush()


if __name__ == "__main__":
    main()
