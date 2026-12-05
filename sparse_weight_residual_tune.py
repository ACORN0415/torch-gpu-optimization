"""Measure residual tiles with the same cuSPARSELt multiply in every graph."""

import argparse
import csv
import random
import statistics

import torch
import triton

from sparse_weight_residual import PreparedResidual
from sparse_weight_split_bench import int32_csr, make_weights


BASELINE = (16, 32, 4)
CONFIRM_TILES = {8: (32, 32, 4), 32: (16, 32, 2), 64: (8, 64, 2), 128: (8, 64, 2)}


TILES = (
    BASELINE, (8, 32, 2), (16, 32, 2), (32, 32, 4), (64, 32, 4),
    (8, 64, 2), (16, 64, 4), (32, 64, 4), (64, 64, 8),
    (8, 128, 4), (16, 128, 4), (32, 128, 8), (64, 128, 8),
)


def capture(fn):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    return graph, output


def measure(graph):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(50):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 20


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--profile-tile", nargs=3, type=int, metavar=("BK", "BN", "WARPS"))
    parser.add_argument("--profile-width", type=int, default=128)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--compare-packing", action="store_true")
    parser.add_argument("--profile-packed", action="store_true")
    args = parser.parse_args()
    if (args.out is None) == (args.profile_tile is None):
        parser.error("select exactly one of --out and --profile-tile")
    if args.profile_packed and args.profile_tile is None:
        parser.error("--profile-packed requires --profile-tile")
    if args.compare_packing and (args.profile_tile is not None or not args.confirm):
        parser.error("--compare-packing requires a confirmation sweep")
    if args.size <= 0 or args.size % 32 or args.size > 65536 or args.profile_width <= 0:
        parser.error("size must be a positive multiple of 32 up to 65536; width must be positive")
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    order = random.Random(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    weights, structured = make_weights(args.size, "random", generator)
    packed = torch.sparse.to_sparse_semi_structured(structured)
    csr = int32_csr(weights - structured)
    residual = PreparedResidual(csr, packed=args.profile_packed)
    packed_residual = PreparedResidual(csr, packed=True) if args.compare_packing else None
    if args.profile_tile is not None:
        rhs = torch.randn(args.size, args.profile_width, device="cuda", dtype=torch.float16,
                          generator=generator)
        profile_tile = tuple(args.profile_tile)
        residual._add_to_fresh_output(rhs, packed @ rhs, tile=profile_tile)
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            for _ in range(32):
                residual._add_to_fresh_output(rhs, packed @ rhs, tile=profile_tile)
            torch.cuda.synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
        return
    rows = []
    for width in (8, 32, 64, 128):
        rhs = torch.randn(args.size, width, device="cuda", dtype=torch.float16, generator=generator)
        reference = (weights.double() @ rhs.double()).half()
        candidates = (BASELINE, CONFIRM_TILES[width]) if args.confirm else TILES
        tiles = list(dict.fromkeys((bk, min(bn, width), warps)
                                   for bk, bn, warps in candidates))
        order.shuffle(tiles)
        runners = {}
        for tile in tiles:
            def run():
                return residual._add_to_fresh_output(rhs, packed @ rhs, tile=tile)

            torch.testing.assert_close(run(), reference, atol=0.125, rtol=0.002)
            runners[tile] = capture(run)
            if packed_residual is not None:
                def run_packed():
                    return packed_residual._add_to_fresh_output(rhs, packed @ rhs, tile=tile)

                torch.testing.assert_close(run_packed(), run(), atol=0, rtol=0)
                runners[("packed", *tile)] = capture(run_packed)
        runners["dense"] = capture(lambda: weights @ rhs)
        rhs.neg_()
        replay_reference = -reference
        for graph, output in runners.values():
            graph.replay()
            torch.testing.assert_close(output, replay_reference, atol=0.125, rtol=0.002)
        if packed_residual is not None:
            for tile in tiles:
                torch.testing.assert_close(runners[("packed", *tile)][1], runners[tile][1],
                                           atol=0, rtol=0)
        samples = {key: [] for key in runners}
        for graph, _ in runners.values():
            for _ in range(10):
                graph.replay()
        torch.cuda.synchronize()
        keys = list(runners)
        for _ in range(7):
            order.shuffle(keys)
            for key in keys:
                samples[key].append(measure(runners[key][0]))
        for key, times in samples.items():
            rows.append(dict(size=args.size, seed=args.seed, rhs=width, tile=key,
                             graph_us=statistics.median(times), min_us=min(times), max_us=max(times),
                             rounds_us=" ".join(f"{value:.5f}" for value in times),
                             gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                             triton_version=triton.__version__, backend=type(packed).__name__))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
