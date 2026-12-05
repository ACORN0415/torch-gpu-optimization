"""Measure weight residency, wall time and output error for weight-only INT8 MoE."""

import csv

import torch
from torch.nn import functional as F

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.moe_quantization import quantize_expert_weights
from torch_gpu_optimization.moe.benchmarks.moe_route_bench import graph_times
from torch_gpu_optimization.moe.benchmarks.moe_router_bench import GRAPH_CALLS, graph_batch


def reference(a, up, down, ids, p, up_scale, down_scale):
    values = []
    up = up.float() * up_scale[:, None, :]
    down = down.float() * down_scale[:, None, :]
    for token, row in enumerate(ids.tolist()):
        output = []
        for expert, probability in zip(row, p[token]):
            gate, u = (a[token].float() @ up[expert]).to(a.dtype).chunk(2)
            hidden = F.silu(gate) * u
            val = (hidden.float() @ down[expert]).to(a.dtype)
            output.append(val.float() * probability)
        values.append(torch.stack(output).sum(0).to(a.dtype))
    return torch.stack(values)


def check():
    for dtype in (torch.float16, torch.bfloat16):
        a = torch.randn(7, 33, device="cuda", dtype=dtype) * 0.2
        w1 = torch.randn(5, 33, 62, device="cuda", dtype=dtype) * 0.2
        w2 = torch.randn(5, 31, 33, device="cuda", dtype=dtype) * 0.2
        w1[0, :, 0] = 0
        q1, s1 = quantize_expert_weights(w1)
        q2, s2 = quantize_expert_weights(w2)
        assert torch.count_nonzero(q1[0, :, 0]).item() == 0
        ids = torch.randint(3, (7, 3), device="cuda", dtype=torch.int32)
        p = torch.rand(7, 3, device="cuda").softmax(1)
        args = (a, q1, q2, ids, p)
        for atomic in (False, True):
            options = dict(fused_swiglu=True, route_kernel_sort=True, fused_combine=atomic, weight_scales=(s1, s2))
            moe_forward(*args, **options)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = moe_forward(*args, **options)
            for _ in range(2):
                ids.add_(2).remainder_(5)
                p.copy_(p.roll(1, 1))
                graph.replay()
                torch.testing.assert_close(out, reference(*args, s1, s2), rtol=0.015, atol=0.003)
    print("FP16/BF16 quantized reference, zero weight column and dynamic graph replay passed.", flush=True)


def size_bytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


@torch.no_grad()
def main():
    torch.manual_seed(205)
    torch.backends.cuda.matmul.allow_tf32 = False
    check()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with open("moe-int8.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("experts", "tokens", "hidden", "intermediate", "top_k", "method",
                         "weight_bytes", "wall_us", "peak_allocated_bytes", "graph_gpu_us",
                         "relative_l2_vs_fp16", "max_abs_vs_fp16", "cosine_vs_fp16"))
        for e, t, h, f, k in ((8, 16, 256, 512, 2), (32, 64, 512, 1024, 2),
                               (32, 256, 512, 1024, 4), (32, 1024, 768, 1536, 4)):
            a = torch.randn(t, h, device="cuda", dtype=torch.float16)
            w1 = (torch.randn(e, 2 * f, h, device="cuda", dtype=a.dtype) * h**-0.5).transpose(-1, -2)
            w2 = (torch.randn(e, h, f, device="cuda", dtype=a.dtype) * f**-0.5).transpose(-1, -2)
            q1, s1 = quantize_expert_weights(w1)
            q2, s2 = quantize_expert_weights(w2)
            ids = torch.arange(t * k, device="cuda", dtype=torch.int32).reshape(t, k) % e
            ids[:3 * t // 4] %= k
            p = torch.rand(t, k, device="cuda").softmax(1)
            options = dict(fused_swiglu=True, route_kernel_sort=True)
            methods = {
                "fp16": lambda: moe_forward(a, w1, w2, ids, p, **options),
                "int8-weight-only": lambda: moe_forward(a, q1, q2, ids, p, **options, weight_scales=(s1, s2)),
            }
            baseline = methods["fp16"]().float()
            quantized = methods["int8-weight-only"]().float()
            delta = quantized - baseline
            l2 = (delta.norm() / baseline.norm()).item()
            max_abs = delta.abs().max().item()
            cosine = F.cosine_similarity(quantized.flatten(), baseline.flatten(), dim=0).item()
            assert torch.isfinite(quantized).all()
            for method in methods.values():
                for _ in range(3):
                    method()
            measurements = list(measure(methods))
            graphs = graph_times({name: graph_batch(method) for name, method in methods.items()})
            for name, wall, peak in measurements:
                quant = name != "fp16"
                storage = size_bytes(q1, q2, s1, s2) if quant else size_bytes(w1, w2)
                row = (e, t, h, f, k, name, storage, round(wall, 2), peak,
                       round(graphs[name] / GRAPH_CALLS, 2), l2 if quant else 0,
                       max_abs if quant else 0, cosine if quant else 1)
                writer.writerow(row)
                print(*row, flush=True)
            sink.flush()


if __name__ == "__main__":
    main()
