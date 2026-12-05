"""Compare project MoE quantization with torchao per-expert Linear."""

import argparse
import csv
import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F
from torchao.quantization import Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_

from torch_gpu_optimization.granite.granite_prepare import benchmark_provenance
from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import sample
from torch_gpu_optimization.moe.moe_forward import combine, moe_forward, prepare_route
from torch_gpu_optimization.moe.benchmarks.moe_int8_tile_tune import inputs
from torch_gpu_optimization.moe.moe_quantization import pack_int4_expert_weights, quantize_expert_weights


def storage_bytes(weight):
    if hasattr(weight, "__tensor_flatten__"):
        fields, _ = weight.__tensor_flatten__()
        return sum(storage_bytes(getattr(weight, field)) for field in fields
                   if isinstance(getattr(weight, field), torch.Tensor))
    return weight.numel() * weight.element_size()


def linears(weight, config):
    layers = []
    for matrix in weight:
        layer = nn.Linear(matrix.shape[0], matrix.shape[1], bias=False, device="meta")
        layer.weight = nn.Parameter(matrix.T.contiguous(), requires_grad=False)
        if config is not None:
            quantize_(layer, config)
        layers.append(layer.weight)
    return layers


def expert_linear(a, up, down):
    gate, value = F.linear(a, up).chunk(2, dim=-1)
    return F.linear(F.silu(gate) * value, down)


def routed_linear(a, up, down, route, probabilities, counts, linear):
    packed = a.index_select(0, route.tokens)
    outputs = [linear(part, w1, w2)
               for part, w1, w2, count in zip(packed.split(counts), up, down, counts, strict=True)
               if count]
    return combine(torch.cat(outputs), route.inverse, probabilities)


def granite_weights(model, layer):
    base = f"model.layers.{layer}.block_sparse_moe"
    with safe_open(model / "model.safetensors", framework="pt") as checkpoint:
        up = checkpoint.get_tensor(base + ".input_linear.weight").to(device="cuda", dtype=torch.bfloat16)
        down = checkpoint.get_tensor(base + ".output_linear.weight").to(device="cuda", dtype=torch.bfloat16)
    return up.transpose(-1, -2), down.transpose(-1, -2)


def peak_bytes(method):
    torch.cuda.synchronize()
    resident = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    output = method()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - resident


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--tokens", nargs="+", type=int, default=(1, 16, 128, 512))
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--compile-experts", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(645 + args.phase)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    up, down = granite_weights(args.model, args.layer)
    experts, hidden, _ = up.shape
    q8_up, s8_up = quantize_expert_weights(up)
    q8_down, s8_down = quantize_expert_weights(down)
    q4_up, s4_up = pack_int4_expert_weights(up, 64)
    q4_down, s4_down = pack_int4_expert_weights(down, 64)
    grouped = {
        "grouped-bf16": (up, down, None, 0),
        "grouped-int8": (q8_up, q8_down, (s8_up, s8_down), 0),
        "grouped-int4": (q4_up, q4_down, (s4_up, s4_down), 64),
    }
    ao_configs = {
        "expert-bf16": None,
        "torchao-int8": Int8WeightOnlyConfig(set_inductor_config=args.compile_experts),
        "torchao-int4": Int4WeightOnlyConfig(group_size=64, set_inductor_config=args.compile_experts,
                                            int4_packing_format="tile_packed_to_4d"),
    }
    expert_weights = {name: (linears(up, config), linears(down, config))
                      for name, config in ao_configs.items()}
    weights = {name: sum(map(storage_bytes, (w1, w2, *(scales or ()))))
               for name, (w1, w2, scales, _) in grouped.items()}
    weights.update({name: sum(storage_bytes(x) for x in (*w1, *w2))
                    for name, (w1, w2) in expert_weights.items()})
    if args.compile_experts:
        compiled = torch.compile(expert_linear, fullgraph=True, dynamic=True)
        weights.update({f"{name}-compiled": weights[name] for name in expert_weights})
    metadata = benchmark_provenance(args.model, args.corpus)
    import torchao
    metadata.update(torchao=torchao.__version__, torch=str(torch.__version__),
                    device=torch.cuda.get_device_name(), layer=args.layer, phase=args.phase,
                    top_k=8, weight_bytes=weights, activation_dtype="bfloat16", route="precomputed",
                    compile_experts=args.compile_experts)
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("tokens", "routing", "method", "clock", "repeat", "us",
                         "weight_bytes", "peak_extra_bytes", "relative_l2", "max_abs_error"))
        for tokens in args.tokens:
            for skew in (False, True):
                a, ids, p = inputs(tokens, 8, skew, 71 + args.phase, experts, hidden)
                a = a.to(torch.bfloat16)
                counts = torch.bincount(ids.flatten().cpu(), minlength=experts).tolist()
                route = prepare_route(ids, experts, kernel_sort=True)
                methods = {
                    name: lambda w1=w1, w2=w2, scales=scales, group=group: moe_forward(
                        a, w1, w2, ids, p, route=route, fused_swiglu=True, weight_scales=scales, int4_group=group)
                    for name, (w1, w2, scales, group) in grouped.items()
                }
                methods.update({
                    name: lambda w1=w1, w2=w2: routed_linear(a, w1, w2, route, p, counts, expert_linear)
                    for name, (w1, w2) in expert_weights.items()
                })
                if args.compile_experts:
                    methods.update({
                        f"{name}-compiled": lambda w1=w1, w2=w2: routed_linear(
                            a, w1, w2, route, p, counts, compiled)
                        for name, (w1, w2) in expert_weights.items()
                    })
                expected = methods["grouped-bf16"]().float()
                stats = {}
                graphs = {}
                for name, method in methods.items():
                    result = method().float()
                    diff = result - expected
                    if not torch.isfinite(result).all():
                        raise ValueError(f"{name} produced nonfinite values")
                    stats[name] = (peak_bytes(method), (diff.norm() / expected.norm()).item(),
                                   diff.abs().max().item())
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = method()
                    graph.replay()
                    torch.testing.assert_close(output.float(), result, rtol=0, atol=0)
                    graphs[name] = (graph, output)
                names = tuple(methods)
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(5):
                        shift = (args.phase + repeat) % len(names)
                        for name in names[shift:] + names[:shift]:
                            method = graphs[name][0].replay if clock == "graph-gpu" else methods[name]
                            us = sample(method, clock, 8, start, end)
                            writer.writerow((tokens, "skewed" if skew else "balanced", name, clock,
                                             repeat + 1, round(us, 4), weights[name], *stats[name]))
                file.flush()
                print(args.layer, tokens, "skewed" if skew else "balanced", "complete", flush=True)


if __name__ == "__main__":
    main()
