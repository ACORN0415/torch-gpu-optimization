"""Compare ordered output combination with FP32 atomics inside the down GEMM."""

import csv

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.benchmarks.moe_forward_bench import reference


def check():
    for dtype in (torch.float16, torch.bfloat16):
        a = torch.randn(11, 33, device="cuda", dtype=dtype) * 0.25
        w1 = torch.randn(5, 33, 62, device="cuda", dtype=dtype) * 0.25
        w2 = torch.randn(5, 31, 33, device="cuda", dtype=dtype) * 0.25
        ids = torch.randint(3, (11, 4), device="cuda", dtype=torch.int32)
        p = torch.rand(11, 4, device="cuda").softmax(1)
        args = (a, w1, w2, ids, p)
        moe_forward(*args, fused_swiglu=True, fused_combine=True)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = moe_forward(*args, fused_swiglu=True, fused_combine=True)
        for _ in range(3):
            ids.add_(1).remainder_(5)
            p.copy_(p.roll(1, 1))
            graph.replay()
            torch.testing.assert_close(out, reference(*args), rtol=0.02, atol=0.003)

        previous = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            ordered = moe_forward(*args, fused_swiglu=True)
            requested = moe_forward(*args, fused_swiglu=True, fused_combine=True)
            torch.testing.assert_close(requested, ordered, rtol=0, atol=0)
        finally:
            torch.use_deterministic_algorithms(previous)
    print("FP16/BF16 independent reference, CUDA Graph replay and deterministic fallback passed.", flush=True)


@torch.no_grad()
def main():
    torch.manual_seed(77)
    torch.backends.cuda.matmul.allow_tf32 = False
    check()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with open("moe-combine.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("experts", "tokens", "hidden", "intermediate", "top_k", "distribution",
                         "method", "wall_us", "peak_allocated_bytes"))
        for e, t, h, f, k in ((8, 32, 128, 256, 2), (8, 1024, 512, 1024, 4),
                              (32, 2048, 768, 1536, 4), (32, 1024, 1024, 256, 4),
                              (32, 1024, 1024, 256, 8)):
            a = torch.randn(t, h, device="cuda", dtype=torch.float16)
            w1 = (torch.randn(e, 2 * f, h, device="cuda", dtype=a.dtype) * h**-0.5).transpose(-1, -2)
            w2 = (torch.randn(e, h, f, device="cuda", dtype=a.dtype) * f**-0.5).transpose(-1, -2)
            for skewed in (False, True):
                ids = torch.arange(t * k, device="cuda", dtype=torch.int32).reshape(t, k) % e
                if skewed:
                    ids[:3 * t // 4] %= k
                p = torch.rand(t, k, device="cuda").softmax(1)
                args = (a, w1, w2, ids, p)
                methods = {
                    "ordered": lambda: moe_forward(*args, fused_swiglu=True),
                    "atomic-combine": lambda: moe_forward(*args, fused_swiglu=True, fused_combine=True),
                }
                expected = methods["ordered"]()
                for _ in range(3):
                    torch.testing.assert_close(methods["atomic-combine"](), expected, rtol=0.02, atol=0.003)
                for name, wall, peak in measure(methods):
                    row = (e, t, h, f, k, "skewed" if skewed else "balanced", name, round(wall, 2), peak)
                    writer.writerow(row)
                    print(*row, flush=True)
                sink.flush()


if __name__ == "__main__":
    main()
