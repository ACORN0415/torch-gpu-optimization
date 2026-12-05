"""Compare native CUTLASS plans with Triton and PyTorch on the same CUDA tensors."""

import argparse
import csv
import ctypes as C
import math
import random
import statistics

import torch

from linear_splitk import linear_splitk, linear_streamk
from sparse_weight_residual_tune import capture, measure


SHAPES = (
    (1, 512, 4096), (16, 2048, 4096), (65, 2048, 1024),
    (129, 4096, 2048), (512, 4096, 4096), (65, 2049, 1025),
)
CUTLASS_METHODS = tuple(
    f"cutlass-{schedule}-{tile}"
    for tile in (128, 64)
    for schedule in ("basic", "splitk", "streamk")
)
TRITON_METHODS = ("triton-splitk", "triton-streamk", "triton-unsplit")
CUTLASS_MISALIGNED_OPERAND = 1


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
    parser.add_argument("--case", type=int, choices=range(len(SHAPES)))
    parser.add_argument("--profile", choices=("torch", *TRITON_METHODS, *CUTLASS_METHODS))
    args = parser.parse_args()
    if args.profile is not None:
        if args.case is None or args.out is not None:
            parser.error("--profile requires --case and excludes --out")
    elif args.out is None:
        parser.error("timing requires --out")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    rng = random.Random(args.seed)
    cutlass = Cutlass(args.library)
    rows = []
    shapes = SHAPES if args.case is None else (SHAPES[args.case],)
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
        statuses = {name: 0 for name in entries}
        tiles = math.ceil(m / 16) * math.ceil(n / 64)
        blocks = math.ceil(k / 32)
        programs = min(sms, tiles * blocks)
        stream_workspace = 0
        if programs > 1 and tiles % programs and blocks > 1:
            stream_workspace = programs * 2 * min(m, 16) * min(n, 64) * 4
        workspaces = {"triton-splitk": 4 * m * n * 4, "triton-unsplit": 0,
                      "triton-streamk": stream_workspace}
        plans = []
        graphs = {}
        try:
            for method, name in enumerate(CUTLASS_METHODS):
                plan, status = cutlass.create(method, a, w, out, 4)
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
