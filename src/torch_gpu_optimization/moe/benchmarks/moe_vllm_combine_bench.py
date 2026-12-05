"""Compare project and vLLM weighted reduction and MoE down projection."""

import argparse
import ast
import csv
from functools import partial
import json
from pathlib import Path
import runpy
import subprocess
from tempfile import TemporaryDirectory

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load

from torch_gpu_optimization.grouped.reference.grouped_gemm import grouped_gemm_direct
from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import _chunked_down, combine, prepare_route
from torch_gpu_optimization.moe.benchmarks.moe_vllm_bench import graph_times


BINDING = """
#include <torch/csrc/stable/library.h>
#include "moe/moe_ops.h"

STABLE_TORCH_LIBRARY_FRAGMENT(project_vllm_combine, m) {
    m.def("moe_sum(Tensor input, Tensor! output, Tensor? topk_ids=None, Tensor? expert_map=None) -> ()");
}
STABLE_TORCH_LIBRARY_IMPL(project_vllm_combine, CUDA, m) {
    m.impl("moe_sum", TORCH_BOX(&moe_sum));
}
"""


def load_sum(source):
    csrc = source.resolve() / "csrc"
    with TemporaryDirectory(prefix="vllm-moe-sum-") as temp:
        binding = Path(temp) / "bind.cpp"
        binding.write_text(BINDING)
        load("project_vllm_moe_sum", sources=[str(binding), str(csrc / "moe/moe_align_sum_kernels.cu")],
             extra_include_paths=[str(csrc)], extra_cuda_cflags=["-O3", "-DUSE_CUDA"],
             is_python_module=False)


def vllm_sum(values):
    out = values.new_empty((values.shape[0], values.shape[2]))
    torch.ops.project_vllm_combine.moe_sum(values, out)
    return out


def load_down_kernel(source):
    # Load only the upstream pointer-path kernel and its helper. The full
    # vLLM package and its CUDA 13 binaries are unnecessary for this control.
    path = source / "vllm/model_executor/layers/fused_moe/fused_moe.py"
    code = path.read_text()
    names = ("write_zeros_to_output", "fused_moe_kernel")
    functions = {node.name: node for node in ast.parse(code).body
                 if isinstance(node, ast.FunctionDef) and node.name in names}
    lines = code.splitlines()
    with TemporaryDirectory(prefix="vllm-moe-down-") as temp:
        file = Path(temp) / "upstream_down.py"
        file.write_text("import triton\nimport triton.language as tl\n\n" + "\n\n".join(
            "\n".join(lines[functions[name].decorator_list[0].lineno - 1:functions[name].end_lineno])
            for name in names))
        return runpy.run_path(str(file))["fused_moe_kernel"]


def down_methods(kernel, tokens, top_k, skewed, widths):
    experts, k, hidden, block_m = 32, 256, 1024, 64
    count = tokens * top_k
    ids = torch.arange(count, dtype=torch.int32).view(tokens, top_k) % experts
    if skewed:
        ids[:tokens * 3 // 4] %= top_k
    indices, blocks = [], []
    for expert in range(experts):
        assigned = (ids.flatten() == expert).nonzero().flatten().tolist()
        blocks.extend([expert] * triton.cdiv(len(assigned), block_m))
        indices.extend(assigned + [count] * (-len(assigned) % block_m))
    sorted_ids = torch.tensor(indices, device="cuda", dtype=torch.int32)
    block_ids = torch.tensor(blocks, device="cuda", dtype=torch.int32)
    padded_count = torch.tensor([len(indices)], device="cuda", dtype=torch.int32)
    route = prepare_route(ids.cuda(), experts, keep_assignments=True, kernel_sort=True)
    p = torch.randn(tokens, top_k, device="cuda").softmax(1)
    a = torch.randn(count, k, device="cuda", dtype=torch.float16)
    packed = a[route.assignments]
    weights = torch.randn(experts, hidden, k, device="cuda", dtype=torch.float16) * k**-0.5
    down = weights.transpose(1, 2)

    def vllm():
        weighted = a.new_empty((tokens, top_k, hidden))
        kernel[(len(blocks) * triton.cdiv(hidden, 128),)](
            a, weights, None, weighted, None, None, None, p, sorted_ids, block_ids, padded_count, None,
            hidden, k, len(indices), count, *a.stride(), weights.stride(0), weights.stride(2), weights.stride(1),
            weighted.stride(1), weighted.stride(2), 0, 0, 0, 0, 0, 0, 0,
            group_n=0, group_k=0, naive_block_assignment=False,
            BLOCK_SIZE_M=64, BLOCK_SIZE_N=128, BLOCK_SIZE_K=32, GROUP_SIZE_M=8,
            SPLIT_K=1, MUL_ROUTED_WEIGHT=True, top_k=1, compute_type=tl.float16,
            use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
            per_channel_quant=False, HAS_BIAS=False, SWAP_AB=False, num_warps=4, num_stages=3,
        )
        return vllm_sum(weighted)

    def ordered():
        return combine(grouped_gemm_direct(packed, down, route.offsets), route.inverse, p)

    def atomic():
        accum = torch.zeros((tokens, hidden), device=a.device, dtype=torch.float32)
        grouped_gemm_direct(packed, down, route.offsets, out=accum,
                            combine_assignments=route.assignments, combine_weights=p)
        return accum.half()

    methods = {"vllm-weighted-down": vllm, "project-ordered": ordered, "project-atomic": atomic}
    methods.update({f"project-chunk-{width}": partial(
        _chunked_down, packed, down, route, p, width, None, None, 0
    ) for width in widths})
    return methods


def benchmark_down(source, out, widths):
    kernel = load_down_kernel(source)
    with (out / "down-combine.csv").open("w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("tokens", "top_k", "routing", "method", "wall_us", "graph_us", "peak_extra_bytes",
                         "max_abs_error_vs_project_ordered"))
        for tokens, top_k in ((64, 2), (256, 4), (1024, 8)):
            for skewed in (False, True):
                methods = down_methods(kernel, tokens, top_k, skewed, widths)
                expected = methods["project-ordered"]()
                errors = {}
                for name, fn in methods.items():
                    observed = fn()
                    torch.testing.assert_close(observed, expected, atol=0.003, rtol=0.003)
                    errors[name] = (observed - expected).abs().max().item()
                del observed
                torch.cuda.synchronize()
                graphs = graph_times(methods, expected)
                for name, wall, peak in measure(methods):
                    writer.writerow((tokens, top_k, "skewed" if skewed else "balanced", name,
                                     round(wall, 3), round(graphs[name], 3), peak, errors[name]))
                sink.flush()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk-widths", type=int, nargs="+", default=(128,))
    parser.add_argument("--down-only", action="store_true")
    args = parser.parse_args()
    if any(not 0 < width <= 1024 for width in args.chunk_widths):
        parser.error("--chunk-widths must be between 1 and 1024")
    load_sum(args.vllm_source)
    args.out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "-C", str(args.vllm_source), "rev-parse", "HEAD"], text=True).strip()
    (args.out / "environment.json").write_text(json.dumps({
        "vllm_source_commit": commit, "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name(), "torch_cuda": torch.version.cuda,
        "chunk_widths": args.chunk_widths, "down_only": args.down_only,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True).strip(),
    }, indent=2) + "\n")
    torch.manual_seed(424)
    if args.down_only:
        benchmark_down(args.vllm_source, args.out, args.chunk_widths)
        return
    with (args.out / "combine.csv").open("w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("tokens", "top_k", "hidden", "scope", "method", "wall_us", "graph_us", "peak_extra_bytes"))
        for tokens in (64, 256, 1024, 4096):
            for top_k in (2, 4, 8):
                hidden = 1024
                x = torch.randn(tokens, top_k, hidden, device="cuda", dtype=torch.float16)
                p = torch.randn(tokens, top_k, device="cuda").softmax(-1)
                inverse = torch.arange(tokens * top_k, device="cuda", dtype=torch.int32)

                def projected():
                    return combine(x.view(-1, hidden), inverse, p)

                def vllm_with_multiply():
                    return vllm_sum(x * p[:, :, None]).half()

                weighted = x * p[:, :, None]
                rounded = weighted.half()
                ones = torch.ones_like(p)
                scopes = {
                    "weighted": ({"project-weighted": projected, "multiply-then-vllm-fp32": vllm_with_multiply},
                                 weighted.sum(1).half()),
                    "preweighted-fp16": ({
                        "project-reduce": lambda: combine(rounded.view(-1, hidden), inverse, ones),
                        "vllm-reduce": lambda: vllm_sum(rounded),
                    }, rounded.float().sum(1).half()),
                }
                for scope, (methods, expected) in scopes.items():
                    for fn in methods.values():
                        torch.testing.assert_close(fn(), expected, atol=0.002, rtol=0.001)
                    torch.cuda.synchronize()
                    graphs = graph_times(methods, expected)
                    for method, wall, peak in measure(methods):
                        writer.writerow((tokens, top_k, hidden, scope, method,
                                         round(wall, 3), round(graphs[method], 3), peak))
                    sink.flush()
                    print(tokens, top_k, scope, graphs, flush=True)
    benchmark_down(args.vllm_source, args.out, args.chunk_widths)


if __name__ == "__main__":
    main()
