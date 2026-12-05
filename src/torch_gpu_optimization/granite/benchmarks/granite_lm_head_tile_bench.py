"""Sweep the fused vocabulary projection on a resident Granite weight matrix."""

import argparse
import csv
from pathlib import Path

import torch
from safetensors import safe_open

from torch_gpu_optimization.granite.granite_lm_head import scaled_lm_head
from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(801)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        weight = checkpoint.get_tensor("model.embed_tokens.weight").cuda()
    head = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
    head.weight = torch.nn.Parameter(weight, requires_grad=False)
    hidden = torch.randn((1, 1, weight.shape[1]), device="cuda", dtype=torch.bfloat16)
    methods = {"torch": lambda: head(hidden) / 6.0}
    methods.update({str(tile): lambda tile=tile: scaled_lm_head(hidden, head, 6.0, tile=tile)
                    for tile in (4, 8, 16)})
    graphs = {mode: capture(call) for mode, call in methods.items()}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = tuple(methods)
    with args.out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("clock", "mode", "repeat", "us"))
        for clock in ("graph-gpu", "eager-wall"):
            for i in range(12):
                shift = i % len(names)
                for mode in names[shift:] + names[:shift]:
                    call = graphs[mode].replay if clock == "graph-gpu" else methods[mode]
                    writer.writerow((clock, mode, i + 1, sample(call, clock, 12, start, end)))


if __name__ == "__main__":
    main()
