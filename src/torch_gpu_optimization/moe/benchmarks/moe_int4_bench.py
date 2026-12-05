"""Measure packed INT4 expert weights against FP16 and weight-only INT8."""

import argparse
import csv

import torch
from torch.nn import functional as F

from torch_gpu_optimization.grouped.reference.grouped_gemm import grouped_gemm_direct
from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.moe_quantization import pack_int4_expert_weights, quantize_expert_weights
from torch_gpu_optimization.moe.benchmarks.moe_quantization_bench import size_bytes
from torch_gpu_optimization.moe.benchmarks.moe_route_bench import graph_times
from torch_gpu_optimization.moe.benchmarks.moe_router_bench import GRAPH_CALLS, graph_batch


def unpack_reference(packed, scales, k, group_size, dtype):
    u = packed.to(torch.int32)
    codes = torch.stack((u & 15, u >> 4), dim=2).flatten(1, 2)[:, :k] - 8
    return (codes.float() * scales.repeat_interleave(group_size, dim=1)[:, :k]).to(dtype)


def pack_reference(weight, group):
    if group:
        packed, scales = pack_int4_expert_weights(weight, group)
        restored = unpack_reference(packed, scales, weight.shape[1], group, weight.dtype)
    else:
        packed, scales = quantize_expert_weights(weight)
        restored = (packed.float() * scales[:, None, :]).to(weight.dtype)
    return packed, scales, restored


def check_scale_fit():
    weight = torch.randn(5, 135, 73, device="cuda", dtype=torch.float16)
    weight[0, :, 0] = 0
    importance = torch.rand((5, 135), device="cuda").square()
    importance[0].zero_()
    absmax, absmax_scale = pack_int4_expert_weights(weight, 32)
    mse, mse_scale = pack_int4_expert_weights(weight, 32, scale_method="mse")
    weighted, weighted_scale = pack_int4_expert_weights(weight, 32, scale_method="mse",
                                                        importance=importance)
    assert absmax.shape == mse.shape == weighted.shape
    assert absmax_scale.shape == mse_scale.shape == weighted_scale.shape
    assert torch.equal(weighted[0], mse[0]) and torch.equal(weighted_scale[0], mse_scale[0])
    torch.testing.assert_close(weighted_scale[0, :, 0], torch.ones_like(weighted_scale[0, :, 0]))
    reference = weight.float()
    absmax_error = (unpack_reference(absmax, absmax_scale, 135, 32, torch.float32) - reference).square()
    mse_error = (unpack_reference(mse, mse_scale, 135, 32, torch.float32) - reference).square()
    weighted_error = (
        unpack_reference(weighted, weighted_scale, 135, 32, torch.float32) - reference
    ).square()
    assert mse_error.sum() < absmax_error.sum()
    assert (weighted_error * importance[..., None]).sum() < (mse_error * importance[..., None]).sum()
    try:
        pack_int4_expert_weights(weight, 32, scale_method="mse", importance=-importance)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative INT4 scale importance was accepted")
    print("MSE scale fits improve their reconstruction objectives and retain the INT4 layout.", flush=True)


def check_scale_after_dot():
    for dtype, group in ((torch.float16, 32), (torch.bfloat16, 64), (torch.bfloat16, 128)):
        a = torch.randn((15, 135), device="cuda", dtype=dtype) / 4
        weights = torch.randn((2, 135, 98), device="cuda", dtype=dtype) / 4
        packed, scales = pack_int4_expert_weights(weights, group)
        dense = unpack_reference(packed, scales, 135, group, torch.float32)
        offsets = torch.tensor([7, 15], device="cuda", dtype=torch.int32)
        args = (a, packed, offsets)
        options = dict(config={"BLOCK_K": group}, weight_scales=scales, int4_group=group,
                       int4_scale_after_dot=True, swiglu=True)
        grouped_gemm_direct(*args, **options)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = grouped_gemm_direct(*args, **options)
        for split in (7, 4):
            offsets[0].fill_(split)
            graph.replay()
            preactivation = torch.cat((a[:split].float() @ dense[0], a[split:].float() @ dense[1])).to(dtype)
            gate, up = preactivation.chunk(2, dim=-1)
            torch.testing.assert_close(actual, F.silu(gate) * up, atol=0.003, rtol=0.015)
    print("Post-dot INT4 precision, SwiGLU and changed-route replay passed.", flush=True)


def check():
    check_scale_fit()
    check_scale_after_dot()
    for dtype, up_group, down_group in (
        (torch.float16, 32, 32), (torch.float16, 64, 64), (torch.bfloat16, 128, 128),
        (torch.float16, 32, 0), (torch.bfloat16, 0, 64), (torch.bfloat16, 32, 64),
    ):
        a = torch.randn(13, 135, dtype=dtype, device="cuda") * 0.2
        w1 = torch.randn(5, 135, 142, dtype=dtype, device="cuda") * 0.2
        w2 = torch.randn(5, 71, 135, dtype=dtype, device="cuda") * 0.2
        w1[0, :, 0] = 0
        q1, s1, d1 = pack_reference(w1, up_group)
        q2, s2, d2 = pack_reference(w2, down_group)
        assert not torch.count_nonzero(d1[0, :, 0]).item()
        ids = torch.randint(5, (13, 3), device="cuda", dtype=torch.int32)
        p = torch.rand(13, 3, device="cuda").softmax(1)
        for combine in ({}, {"fused_combine": True}, {"combine_chunk_cols": 64}):
            options = dict(fused_swiglu=True, route_kernel_sort=True, **combine)
            # Preserve coverage of the existing shared-group default.
            override = {} if up_group == down_group else {"down_int4_group": down_group}
            quant = dict(**options, weight_scales=(s1, s2), int4_group=up_group, **override)
            moe_forward(a, q1, q2, ids, p, **quant)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                actual = moe_forward(a, q1, q2, ids, p, **quant)
            for _ in range(2):
                ids.add_(1).remainder_(5)
                p.copy_(p.roll(1, 1))
                graph.replay()
                # The dense control rounds dequantized INT8 codes before dot;
                # the fused path applies their scales after FP32 accumulation.
                atol = 0.002 if up_group and down_group else 0.004
                torch.testing.assert_close(actual, moe_forward(a, d1, d2, ids, p, **options),
                                           rtol=0.015, atol=atol)
    print("Packed and mixed INT4/INT8, odd K, zero channels, combine variants and changed-route replay passed.", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group-size", type=int, choices=(32, 64, 128), default=64,
                        help="Number of input channels sharing an INT4 weight scale.")
    group = parser.parse_args().group_size
    torch.manual_seed(587)
    torch.backends.cuda.matmul.allow_tf32 = False
    check()
    print(torch.__version__, torch.cuda.get_device_name(), "INT4 group size:", group, flush=True)
    with open("moe-int4.csv", "w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("experts", "tokens", "hidden", "intermediate", "top_k", "method",
                         "weight_bytes", "wall_us", "peak_allocated_bytes", "graph_gpu_us",
                         "relative_l2_vs_fp16", "cosine_vs_fp16"))
        for e, t, h, f, k in ((8, 32, 256, 512, 2), (32, 256, 512, 1024, 4),
                               (32, 1024, 768, 1536, 4)):
            a = torch.randn(t, h, device="cuda", dtype=torch.float16)
            w1 = (torch.randn(e, 2 * f, h, device="cuda", dtype=a.dtype) * h**-0.5).transpose(-1, -2)
            w2 = (torch.randn(e, h, f, device="cuda", dtype=a.dtype) * f**-0.5).transpose(-1, -2)
            q1, s1 = quantize_expert_weights(w1)
            q2, s2 = quantize_expert_weights(w2)
            q41, s41 = pack_int4_expert_weights(w1, group)
            q42, s42 = pack_int4_expert_weights(w2, group)
            ids = torch.arange(t * k, device="cuda", dtype=torch.int32).reshape(t, k) % e
            ids[:3 * t // 4] %= k
            p = torch.rand(t, k, device="cuda").softmax(1)
            options = dict(fused_swiglu=True, route_kernel_sort=True)
            methods = {
                "fp16": lambda: moe_forward(a, w1, w2, ids, p, **options),
                "int8": lambda: moe_forward(a, q1, q2, ids, p, **options, weight_scales=(s1, s2)),
                "int4": lambda: moe_forward(a, q41, q42, ids, p, **options, weight_scales=(s41, s42),
                                            int4_group=group),
            }
            storage = dict(fp16=size_bytes(w1, w2), int8=size_bytes(q1, q2, s1, s2),
                           int4=size_bytes(q41, q42, s41, s42))
            baseline = methods["fp16"]().float()
            errors = {}
            for name, method in methods.items():
                output = method().float()
                assert torch.isfinite(output).all()
                errors[name] = (((output - baseline).norm() / baseline.norm()).item(),
                                F.cosine_similarity(output.flatten(), baseline.flatten(), dim=0).item())
                for _ in range(3):
                    method()
            measurements = list(measure(methods))
            graphs = graph_times({name: graph_batch(method) for name, method in methods.items()})
            for name, wall, peak in measurements:
                row = (e, t, h, f, k, name, storage[name], round(wall, 2), peak,
                       round(graphs[name] / GRAPH_CALLS, 2), *errors[name])
                writer.writerow(row)
                print(*row, flush=True)
            sink.flush()


if __name__ == "__main__":
    main()
