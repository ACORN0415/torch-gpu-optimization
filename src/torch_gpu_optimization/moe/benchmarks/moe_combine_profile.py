"""Capture warm routed down-projection and ordered-combine kernels."""

import argparse

import torch

from torch_gpu_optimization.grouped.reference.grouped_gemm import grouped_gemm_direct
from torch_gpu_optimization.moe.moe_forward import _chunked_down, combine, prepare_route


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ordered", "chunk-128", "chunk-256", "chunk-512"), required=True)
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--skewed", action="store_true")
    parser.add_argument("--token-tiles", action="store_true")
    args = parser.parse_args()
    if min(args.tokens, args.top_k, args.hidden, args.iterations) < 1 or args.top_k > 16:
        parser.error("positive sizes and top-k at most 16 are required")

    if args.mode != "ordered" and int(args.mode.split("-")[1]) >= args.hidden:
        parser.error("the stripe width must be smaller than hidden for the chunked path")
    torch.manual_seed(424)
    tokens, top_k, hidden = args.tokens, args.top_k, args.hidden
    experts, intermediate = 32, 256
    ids = torch.arange(tokens * top_k, device="cuda", dtype=torch.int32).view(tokens, top_k) % experts
    if args.skewed:
        ids[:tokens * 3 // 4] %= top_k
    route = prepare_route(ids, experts, kernel_sort=True)
    projections = torch.randn(tokens * top_k, intermediate, device="cuda", dtype=torch.float16)
    weights = torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.float16).transpose(-1, -2)
    probabilities = torch.randn(tokens, top_k, device="cuda").softmax(1)

    def ordered(token_tiles=False):
        projected = grouped_gemm_direct(projections, weights, route.offsets)
        return combine(projected, route.inverse, probabilities, token_tiles=token_tiles)

    def selected():
        if args.mode == "ordered":
            return ordered(args.token_tiles)
        width = int(args.mode.split("-")[1])
        return _chunked_down(projections, weights, route, probabilities, width, None, None, 0,
                             token_tiles=args.token_tiles)

    torch.testing.assert_close(selected(), ordered(), atol=0, rtol=0)
    for _ in range(5):
        selected()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        with torch.cuda.nvtx.range(f"moe/{args.mode}"):
            for _ in range(args.iterations):
                selected()
            torch.cuda.synchronize()
    finally:
        torch.cuda.profiler.stop()


if __name__ == "__main__":
    main()
