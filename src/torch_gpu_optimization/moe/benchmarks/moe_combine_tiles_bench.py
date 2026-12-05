"""Evaluate ordered token-column tiles with equal outputs and allocations."""

import argparse
import csv
from pathlib import Path

import torch

from torch_gpu_optimization.grouped.reference.grouped_gemm import grouped_gemm_direct
from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.moe.moe_forward import _chunked_down, combine, prepare_route


def assert_bits(actual, expected):
    torch.testing.assert_close(actual.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0)


def check():
    for dtype in (torch.float16, torch.bfloat16):
        for tokens, width, top_k in ((0, 73, 2), (19, 73, 1), (9, 129, 2), (13, 513, 4),
                                     (13, 1025, 8), (5, 257, 16)):
            source = torch.randn(tokens * top_k, width + 3, device="cuda", dtype=dtype)[:, :width]
            inverse = torch.randperm(tokens * top_k, device="cuda", dtype=torch.int32)
            probabilities = torch.randn(tokens, top_k, device="cuda").softmax(-1)
            out = source.new_empty((tokens, width + 7))[:, :width]
            assert_bits(combine(source, inverse, probabilities, out=out, token_tiles=True),
                        combine(source, inverse, probabilities))
            assert_bits(combine(source, None, probabilities, token_tiles=True),
                        combine(source, None, probabilities))
            if tokens:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    combine(source, inverse, probabilities, out=out, token_tiles=True)
                inverse.copy_(inverse.roll(1))
                graph.replay()
                assert_bits(out, combine(source, inverse, probabilities))
    source = torch.zeros((1, 65535 * 256 + 1), device="cuda", dtype=torch.float16)
    probabilities = torch.ones((1, 1), device="cuda")
    assert_bits(combine(source, None, probabilities, token_tiles=True), source)
    print("Bitwise parity for FP16/BF16, odd widths, strided output, empty tokens and changed routes.", flush=True)


def methods(tokens, hidden, skewed):
    top_k, experts, intermediate = 8, 32, 256
    ids = torch.arange(tokens * top_k, device="cuda", dtype=torch.int32).view(tokens, top_k) % experts
    if skewed:
        ids[:tokens * 3 // 4] %= top_k
    route = prepare_route(ids, experts, kernel_sort=True)
    projections = torch.randn(tokens * top_k, intermediate, device="cuda", dtype=torch.float16)
    weights = torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.float16).transpose(-1, -2)
    probabilities = torch.randn(tokens, top_k, device="cuda").softmax(1)
    source = grouped_gemm_direct(projections, weights, route.offsets)

    def run(mode, token_tiles):
        if mode == "combine":
            return combine(source, route.inverse, probabilities, token_tiles=token_tiles)
        if mode == "ordered":
            x = grouped_gemm_direct(projections, weights, route.offsets)
            return combine(x, route.inverse, probabilities, token_tiles=token_tiles)
        return _chunked_down(projections, weights, route, probabilities, int(mode), None, None, 0,
                             token_tiles=token_tiles)
    return run


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(551 + args.phase)
    args.out.mkdir(parents=True, exist_ok=True)
    check()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("tokens", "hidden", "routing", "scope", "clock", "repeat", "token_tiles", "us"))
        for tokens in (64, 256, 1024):
            for hidden in (1024, 1025):
                for skewed in (False, True):
                    run = methods(tokens, hidden, skewed)
                    for mode in ("combine", "ordered", "256", "512"):
                        callbacks = [lambda enabled=enabled: run(mode, enabled) for enabled in (False, True)]
                        assert_bits(callbacks[0](), callbacks[1]())
                        graphs = [capture(callback) for callback in callbacks]
                        for clock in ("graph-gpu", "eager-wall"):
                            for repeat in range(5):
                                order = (False, True) if (repeat + args.phase) % 2 == 0 else (True, False)
                                for enabled in order:
                                    fn = graphs[enabled].replay if clock == "graph-gpu" else callbacks[enabled]
                                    writer.writerow((tokens, hidden, "skewed" if skewed else "balanced",
                                                     mode, clock, repeat + 1, enabled,
                                                     round(sample(fn, clock, 12, start, end), 4)))
                    f.flush()
                    print(tokens, hidden, skewed, "complete", flush=True)


if __name__ == "__main__":
    main()
