"""Run a fixed INT8 MoE matrix on Ampere and Ada without retuning per GPU."""

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import subprocess
import sys

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure
from torch_gpu_optimization.moe.moe_forward import moe_forward
from torch_gpu_optimization.moe.moe_quantization import quantize_expert_weights
from torch_gpu_optimization.moe.benchmarks.moe_route_bench import graph_times
from torch_gpu_optimization.moe.benchmarks.moe_router_bench import GRAPH_CALLS, graph_batch
from torch_gpu_optimization.moe.moe_tile_policy import MEDIUM_INT8_TILE, SMALL_INT8_TILE, select_int8_tile


EXPERTS = 32
HIDDEN = 512
INTERMEDIATE = 1024
SEED = 7321
CONFIGS = {
    "default": None,
    "sm86-small": SMALL_INT8_TILE,
    "medium": MEDIUM_INT8_TILE,
}
SUITES = {
    "baseline": ((32, 2), (64, 2), (256, 4), (1024, 4)),
    "boundary": ((256, 4), (257, 4)),
    "transition": ((384, 4), (512, 4), (768, 4)),
    "crossover": ((576, 4), (640, 4), (704, 4)),
    "held-out": ((48, 2), (128, 4), (320, 4), (640, 4), (896, 4), (1536, 4)),
}


def fingerprint(tensors):
    """Hash the CPU fixtures before transfer using PyTorch serialization."""
    target = io.BytesIO()
    torch.save(tensors, target)
    return hashlib.sha256(target.getbuffer()).hexdigest()


def collect(args, vllm_experts=None, vllm_config=None):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    w1 = (torch.randn(EXPERTS, 2 * INTERMEDIATE, HIDDEN, generator=generator)
          * HIDDEN**-0.5).half()
    w2 = (torch.randn(EXPERTS, HIDDEN, INTERMEDIATE, generator=generator)
          * INTERMEDIATE**-0.5).half()
    weights_hash = fingerprint((w1, w2))
    q1, s1 = quantize_expert_weights(w1.cuda().transpose(-1, -2))
    q2, s2 = quantize_expert_weights(w2.cuda().transpose(-1, -2))
    del w1, w2
    vllm_quant = vllm_config(s1, s2) if vllm_config is not None else None
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    repo = Path(__file__).resolve().parent
    metadata = {
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()),
        "device": device.name,
        "compute_capability": [device.major, device.minor],
        "total_memory_bytes": device.total_memory,
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                          text=True).strip(),
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "cuda": torch.version.cuda,
        "vllm": importlib.metadata.version("vllm") if args.with_vllm else None,
        "seed": SEED,
        "suite": args.suite,
        "fixture_hash": weights_hash,
        "tiles": CONFIGS,
    }
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata), flush=True)
    with (args.out / "moe-cross-gpu.csv").open("w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("repeat", "tokens", "top_k", "routing", "input_hash", "method",
                         "wall_us", "peak_temp_bytes", "graph_gpu_us", "selected_rows"))
        for tokens, top_k in SUITES[args.suite]:
            host_a = torch.randn((tokens, HIDDEN), generator=generator).half()
            host_p = torch.randn((tokens, top_k), generator=generator).softmax(1)
            a, p = host_a.cuda(), host_p.cuda()
            for skewed in (False, True):
                host_ids = torch.arange(tokens * top_k, dtype=torch.int32).reshape(tokens, top_k) % EXPERTS
                if skewed:
                    host_ids[:3 * tokens // 4] %= top_k
                input_hash = fingerprint((host_a, host_ids, host_p))
                ids = host_ids.cuda()
                common = dict(fused_swiglu=True, route_kernel_sort=True, weight_scales=(s1, s2))
                methods = {
                    name: lambda tile=tile: moe_forward(
                        a, q1, q2, ids, p, **common, config=tile, down_config=tile)
                    for name, tile in CONFIGS.items()
                }
                picked = None
                if args.suite in ("boundary", "crossover", "held-out"):
                    methods["auto"] = lambda: moe_forward(a, q1, q2, ids, p, **common, auto_int8_tiles=True)
                    picked = select_int8_tile(device.name, tokens, EXPERTS, HIDDEN, INTERMEDIATE, top_k)
                if vllm_experts is not None:
                    methods["vllm-default"] = lambda: vllm_experts(
                        a, q1.transpose(-1, -2), q2.transpose(-1, -2), p, ids, quant_config=vllm_quant)
                expected = methods["default"]()
                for fn in methods.values():
                    for _ in range(3):
                        torch.testing.assert_close(fn(), expected, rtol=0.025, atol=0.006)
                if "auto" in methods:
                    selected = "default" if picked is None else "sm86-small" if picked["BLOCK_M"] == 16 else "medium"
                    torch.testing.assert_close(methods["auto"](), methods[selected](), rtol=0, atol=0)
                for repeat in range(1, args.repeats + 1):
                    wall = list(measure(methods))
                    graph = graph_times({name: graph_batch(fn) for name, fn in methods.items()})
                    for name, elapsed, peak in wall:
                        row = (repeat, tokens, top_k, "skewed" if skewed else "balanced",
                               input_hash, name, round(elapsed, 2), peak,
                               round(graph[name] / GRAPH_CALLS, 2),
                               picked["BLOCK_M"] if name == "auto" and picked else "")
                        writer.writerow(row)
                        print(*row[:4], *row[5:], flush=True)
                    sink.flush()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--with-vllm", action="store_true")
    parser.add_argument("--suite", choices=SUITES, default="baseline")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    vllm_experts = vllm_config = None
    if args.with_vllm:
        from vllm.model_executor.layers.fused_moe.config import int8_w8a16_moe_quant_config as vllm_config
        from vllm.model_executor.layers.fused_moe.fused_moe import fused_experts as vllm_experts
    collect(args, vllm_experts, vllm_config)


if __name__ == "__main__":
    main()
