"""Compare native CUTLASS plans with Triton and PyTorch on the same CUDA tensors."""

import argparse
import csv
import ctypes as C
from functools import partial
import math
import random
import statistics

import torch

from torch_gpu_optimization.linear.linear_splitk import (
    _compact_tail_span, deep_splitk_config, linear_splitk, linear_streamk, linear_tail_splitk,
)
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


SHAPES = (
    (1, 512, 4096), (16, 2048, 4096), (65, 2048, 1024),
    (129, 4096, 2048), (512, 4096, 4096), (65, 2049, 1025),
)
STREAM_SHAPES = ((16, 2048, 4096), (129, 4096, 2048), (512, 4096, 4096),
                 (130, 4096, 2048), (513, 4096, 4096), (65, 2049, 1025))
STREAM_OPTIONS = {
    "triton-streamk-32x2": (32, 2, 4),
    "triton-streamk-16x3": (16, 3, 3),
    "triton-streamk-64x2": (64, 2, 3),
    "triton-streamk-64x3": (64, 3, 3),
}
TAIL_SHAPES = ((129, 4096, 2048), (512, 4096, 4096), (513, 4096, 4096),
               (64, 4384, 4096), (65, 2049, 1025), (257, 4032, 3072))
TAIL_OPTIONS = {
    "triton-tail-32x2": (32, 2, 1, 4),
    "triton-tail-64x2": (64, 2, 1, 4),
    "triton-tail-64x4-wave2": (64, 4, 2, 4),
    "triton-tail-64x2-row-major": (64, 2, 1, 1),
}
DEEP_K_SHAPES = ((1, 64, 131072), (1, 192, 65536), (4, 384, 32768),
                 (16, 1536, 16384), (16, 2048, 4096))
DEEP_K_SPLITS = (8, 16, 32, 64, 128)
NARROW_SHAPES = (*DEEP_K_SHAPES, (1, 128, 98304), (8, 768, 24576))
POLICY_SHAPES = (
    (1, 32, 196608), (1, 96, 81920), (2, 256, 49152), (7, 640, 28672),
    (12, 1280, 12288), (15, 1792, 8192), (3, 255, 32771), (16, 4096, 4096),
    (1, 2048, 4096),
)
NARROW_STUDY_OPTIONS = {
    f"triton-narrow-{tile_n}-{tile_k}-{splits}": (tile_n, tile_k, splits)
    for tile_n in (16, 32)
    for tile_k in (32, 64)
    for splits in (4, 8, 16, 32, 64)
}
NARROW_STUDY_OPTIONS.update({
    f"triton-wide-k64-{splits}": (64, 64, splits)
    for splits in (4, *DEEP_K_SPLITS)
})
CUTLASS_METHODS = tuple(
    f"cutlass-{schedule}-{tile}"
    for tile in (128, 64)
    for schedule in ("basic", "splitk", "streamk")
)
DEEP_K_CUTLASS = {
    f"{name}-{splits}": (method, splits)
    for method, name in enumerate(CUTLASS_METHODS) if name.startswith("cutlass-splitk-")
    for splits in DEEP_K_SPLITS
}
DEEP_K_STREAM = {
    f"triton-deep-stream-{waves}-{layout}": (waves, layout == "compact")
    for waves in (1, 2) for layout in ("padded", "compact")
}
DEEP_K_TRITON_SPLIT = {f"triton-deep-split-{splits}": splits for splits in DEEP_K_SPLITS}
TRITON_METHODS = ("triton-splitk", "triton-streamk", "triton-unsplit")
CUTLASS_MISALIGNED_OPERAND = 1


def stream_workspace_bytes(m, n, k, tile_m, workers):
    tiles = math.ceil(m / tile_m) * math.ceil(n / 64)
    blocks = math.ceil(k / 32)
    workers = min(workers, tiles * blocks)
    if workers > 1 and tiles % workers and blocks > 1:
        return workers * 2 * min(m, tile_m) * min(n, 64) * 4
    return 0


def split_workspace_bytes(m, n, k, tile_k, splits):
    if splits == 1:
        return 0
    blocks = math.ceil(k / tile_k)
    active = math.ceil(blocks / math.ceil(blocks / splits))
    return active * m * n * 4


class Cutlass:
    def __init__(self, path):
        self.lib = C.CDLL(path)
        ptr = C.c_void_p
        self.lib.create_plan.argtypes = [C.POINTER(ptr), *([C.c_int] * 5), *([ptr] * 4)]
        self.lib.run_plan.argtypes = [ptr, ptr]
        self.lib.workspace_bytes.argtypes = [ptr]
        self.lib.workspace_bytes.restype = C.c_size_t
        self.lib.destroy_plan.argtypes = [ptr]
        self.lib.destroy_plan.restype = None

    def create(self, method, a, w, out, splits):
        plan = C.c_void_p()
        stream = torch.cuda.current_stream().cuda_stream
        status = self.lib.create_plan(C.byref(plan), method, a.shape[0], w.shape[0], a.shape[1],
                                      splits, a.data_ptr(), w.data_ptr(), out.data_ptr(), stream)
        return plan, status

    def run(self, plan, out):
        status = self.lib.run_plan(plan, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"CUTLASS run failed with status {status}")
        return out


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--case", type=int)
    parser.add_argument("--profile", choices=("torch", *TRITON_METHODS, *CUTLASS_METHODS,
                                              *STREAM_OPTIONS, *TAIL_OPTIONS, *DEEP_K_CUTLASS,
                                              *DEEP_K_STREAM, *DEEP_K_TRITON_SPLIT,
                                              *NARROW_STUDY_OPTIONS, "triton-deep-policy"))
    study = parser.add_mutually_exclusive_group()
    study.add_argument("--stream-tiles", action="store_true")
    study.add_argument("--tail-tiles", action="store_true")
    study.add_argument("--deep-k", action="store_true")
    study.add_argument("--deep-k-narrow", action="store_true")
    study.add_argument("--deep-k-policy", action="store_true")
    args = parser.parse_args()
    if args.profile is not None:
        if args.case is None or args.out is not None:
            parser.error("--profile requires --case and excludes --out")
    elif args.out is None:
        parser.error("timing requires --out")
    if args.profile in STREAM_OPTIONS and not args.stream_tiles:
        parser.error("the selected profile requires --stream-tiles")
    if args.profile in TAIL_OPTIONS and not args.tail_tiles:
        parser.error("the selected profile requires --tail-tiles")
    sweep_tiles = args.deep_k_narrow or args.deep_k_policy
    deep_k = args.deep_k or sweep_tiles
    if args.profile in (*DEEP_K_CUTLASS, *DEEP_K_STREAM, *DEEP_K_TRITON_SPLIT) and not deep_k:
        parser.error("the selected profile requires a deep-K study")
    if args.profile in NARROW_STUDY_OPTIONS and not sweep_tiles:
        parser.error("the selected profile requires a tile sweep")
    if args.profile == "triton-deep-policy" and not args.deep_k_policy:
        parser.error("the selected profile requires --deep-k-policy")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    rng = random.Random(args.seed)
    cutlass = Cutlass(args.library)
    rows = []
    shapes = STREAM_SHAPES if args.stream_tiles else SHAPES
    if args.tail_tiles:
        shapes = TAIL_SHAPES
    if deep_k:
        shapes = NARROW_SHAPES if args.deep_k_narrow else DEEP_K_SHAPES
    if args.deep_k_policy:
        shapes = POLICY_SHAPES
    if args.case is not None and not 0 <= args.case < len(shapes):
        parser.error("--case is out of range for the selected study")
    if args.case is not None:
        shapes = (shapes[args.case],)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for m, n, k in shapes:
        a, w = (torch.randn(r, k, device="cuda", dtype=torch.float16) for r in (m, n))
        out = torch.empty(m, n, device=a.device, dtype=a.dtype)
        ref = (a.double() @ w.double().T).half()
        entries = {
            "torch": lambda: torch.mm(a, w.T, out=out),
            "triton-splitk": lambda: linear_splitk(a, w, splits=4, compact_splits=True, out=out),
            "triton-streamk": lambda: linear_streamk(a, w, compact_workspace=True, out=out),
            "triton-unsplit": lambda: linear_splitk(
                a, w, tile_m=64 if m >= 128 else 32, group_m=4, full_k=True, out=out
            ),
        }
        workspaces = {"triton-splitk": split_workspace_bytes(m, n, k, 32, 4), "triton-unsplit": 0,
                      "triton-streamk": stream_workspace_bytes(m, n, k, 16, sms)}
        if args.stream_tiles:
            for name, (tile_m, waves, stages) in STREAM_OPTIONS.items():
                workers = sms * waves
                entries[name] = partial(linear_streamk, a, w, out=out, tile_m=tile_m,
                                        programs=workers, stages=stages, full_k=True,
                                        compact_workspace=True)
                workspaces[name] = stream_workspace_bytes(m, n, k, tile_m, workers)
        if args.tail_tiles:
            for name, (tile_m, splits, waves, group_m) in TAIL_OPTIONS.items():
                wave_size = sms * waves
                entries[name] = partial(linear_tail_splitk, a, w, out=out, tile_m=tile_m,
                                        splits=splits, wave_size=wave_size, group_m=group_m, stages=3,
                                        full_k=True, compact_workspace=True)
                tiles = math.ceil(m / tile_m) * math.ceil(n / 64)
                prefix, tail = divmod(tiles, wave_size)
                workspaces[name] = (
                    splits * 4 * _compact_tail_span(m, n, prefix * wave_size, 64, tile_m)
                    if tail and k > 32 else 0
                )
        if deep_k:
            for name, splits in DEEP_K_TRITON_SPLIT.items():
                entries[name] = partial(linear_splitk, a, w, splits=splits, compact_splits=True, out=out)
                workspaces[name] = split_workspace_bytes(m, n, k, 32, splits)
            for name, (waves, compact) in DEEP_K_STREAM.items():
                workers = sms * waves
                entries[name] = partial(linear_streamk, a, w, programs=workers,
                                        compact_workspace=compact, out=out)
                compact_bytes = stream_workspace_bytes(m, n, k, 16, workers)
                workspaces[name] = compact_bytes if compact else (
                    workers * 2 * 16 * 64 * 4 if compact_bytes else 0
                )
        if sweep_tiles:
            for name, (tile_n, tile_k, splits) in NARROW_STUDY_OPTIONS.items():
                entries[name] = partial(linear_splitk, a, w, splits=splits, tile_n=tile_n,
                                        tile_k=tile_k, compact_splits=True, out=out)
                workspaces[name] = split_workspace_bytes(m, n, k, tile_k, splits)
        if args.deep_k_policy:
            settings = deep_splitk_config(m, n, k, sms)
            entries["triton-deep-policy"] = partial(linear_splitk, a, w, out=out, **settings)
            workspaces["triton-deep-policy"] = split_workspace_bytes(
                m, n, k, settings["tile_k"], settings["splits"]
            )
        statuses = {name: 0 for name in entries}
        plans = []
        graphs = {}
        try:
            native_methods = {name: (method, 4) for method, name in enumerate(CUTLASS_METHODS)}
            if deep_k:
                native_methods.update(DEEP_K_CUTLASS)
            for name, (method, splits) in native_methods.items():
                plan, status = cutlass.create(method, a, w, out, splits)
                statuses[name] = status
                if status == CUTLASS_MISALIGNED_OPERAND and (n % 8 or k % 8):
                    continue
                if status:
                    raise RuntimeError(f"{name} setup failed for {(m, n, k)} with status {status}")
                plans.append(plan)
                workspaces[name] = cutlass.lib.workspace_bytes(plan)
                entries[name] = lambda plan=plan: cutlass.run(plan, out)
            if args.profile is not None:
                if args.profile not in entries:
                    raise RuntimeError(f"{args.profile}: unsupported status {statuses[args.profile]}")
                run = entries[args.profile]
                for _ in range(10):
                    run()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                for _ in range(32):
                    run()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStop()
                return
            errors = {}
            for name, run in entries.items():
                out.fill_(float("nan"))
                errors[name] = (run().float() - ref.float()).abs().max().item()
                torch.testing.assert_close(out, ref, atol=0.125, rtol=0.002, msg=lambda s: f"{name}: {s}")
                graphs[name], _ = capture(run)
            a.neg_()
            for name, graph in graphs.items():
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(
                    out, -ref, atol=0.125, rtol=0.002, msg=lambda s: f"{name} replay: {s}"
                )
                for _ in range(10):
                    graph.replay()
            torch.cuda.synchronize()
            names = list(graphs)
            batches = {name: [] for name in names}
            for _ in range(7):
                rng.shuffle(names)
                for name in names:
                    batches[name].append(measure(graphs[name]))
            for name, status in statuses.items():
                samples = batches.get(name, ())
                rows.append({
                    "m": m, "n": n, "k": k, "seed": args.seed, "method": name,
                    "cutlass_status": status,
                    "graph_us": statistics.median(samples) if samples else None,
                    "workspace_bytes": workspaces.get(name),
                    "max_abs_from_fp64": errors.get(name),
                    "rounds_us": " ".join(f"{sample:.5f}" for sample in samples),
                })
        finally:
            torch.cuda.synchronize()
            graph = None
            graphs.clear()
            for plan in plans:
                cutlass.lib.destroy_plan(plan)
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
