"""Compare prepared Triton with padded CUTLASS on identical logical GEMMs."""

import argparse
from contextlib import ExitStack
import csv
from dataclasses import dataclass
from functools import partial
import random
from statistics import median
from typing import Callable

import torch

from torch_gpu_optimization.linear.benchmarks.cutlass_linear_compare_bench import CUTLASS_METHODS, DEEP_K_CUTLASS, Cutlass, split_workspace_bytes
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_bench import SHAPES
from torch_gpu_optimization.linear.linear_splitk import deep_splitk_config, linear_splitk, prepare_deep_splitk
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


PREPARED_SPLITS = (32, 64, 16, 8)
RAW_SPLITS = (32, 32, 16, 8)


@dataclass
class Method:
    run: Callable[[], torch.Tensor]
    output: torch.Tensor
    workspace_bytes: int | None = None
    staging_bytes: int = 0
    splits: int = 0
    reset_staging: Callable[[], None] | None = None


def round_up(size, alignment):
    return (size + alignment - 1) // alignment * alignment


class PaddedOperands:
    def __init__(self, a, w, k_alignment):
        m, k = a.shape
        n = w.shape[0]
        padded_k, padded_n = round_up(k, k_alignment), round_up(n, 8)
        self.source = a
        self.activation = a.new_zeros((m, padded_k))
        self.live = self.activation[:, :k]
        self.weight = w.new_zeros((padded_n, padded_k))
        self.weight[:n, :k].copy_(w)
        self.output = a.new_empty((m, padded_n))
        self.logical_output = self.output[:, :n]
        self.staging_bytes = sum(t.numel() * t.element_size()
                                 for t in (self.activation, self.weight, self.output))

    def execute(self, gemm, copy_out=None):
        self.live.copy_(self.source)
        gemm()
        if copy_out is None:
            return self.logical_output
        return copy_out.copy_(self.logical_output)

    def reset(self):
        self.live.fill_(float("nan"))
        self.logical_output.fill_(float("nan"))


def native_methods(cutlass, stack, operands, k_alignment, out):
    candidates = {name: (method, 4) for method, name in enumerate(CUTLASS_METHODS)}
    candidates.update(DEEP_K_CUTLASS)
    entries = {}
    for name, (method, splits) in candidates.items():
        plan, status = cutlass.create(method, operands.activation, operands.weight, operands.output, splits)
        if status:
            raise RuntimeError(f"{name} rejected padded operands with status {status}")
        stack.callback(cutlass.lib.destroy_plan, plan)
        gemm = partial(cutlass.run, plan, operands.output)
        workspace = cutlass.lib.workspace_bytes(plan)
        for layout, target, logical_out in (("view", None, operands.logical_output), ("compact", out, out)):
            entries[f"{name}-k{k_alignment}-{layout}"] = Method(
                partial(operands.execute, gemm, copy_out=target), logical_out, workspace, operands.staging_bytes,
                splits if "-splitk-" in name else 0, operands.reset,
            )
    return entries


def profile(run, use_graph):
    if use_graph:
        graph, _ = capture(run)
        run = graph.replay
    for _ in range(10):
        run()
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        for _ in range(32):
            run()
        torch.cuda.synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()


def timings(entries, a, ref, rng):
    graphs, errors = {}, {}
    for name, method in entries.items():
        method.output.fill_(float("nan"))
        if method.reset_staging is not None:
            method.reset_staging()
        actual = method.run()
        torch.testing.assert_close(actual, ref, atol=0.125, rtol=0.002)
        errors[name] = (actual.float() - ref.float()).abs().max().item()
        graphs[name], _ = capture(method.run)
    a.neg_()
    for name, graph in graphs.items():
        method = entries[name]
        method.output.fill_(float("nan"))
        if method.reset_staging is not None:
            method.reset_staging()
        graph.replay()
        torch.testing.assert_close(method.output, -ref, atol=0.125, rtol=0.002)
        for _ in range(10):
            graph.replay()
    torch.cuda.synchronize()
    names = list(graphs)
    samples = {name: [] for name in names}
    for _ in range(7):
        rng.shuffle(names)
        for name in names:
            samples[name].append(measure(graphs[name]))
    torch.cuda.synchronize()
    return samples, errors


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--case", type=int, choices=range(len(SHAPES)))
    parser.add_argument("--out")
    parser.add_argument("--profile")
    parser.add_argument("--profile-graph", action="store_true")
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or (args.profile and args.case is None):
        parser.error("select --out or --case with --profile")
    if args.profile_graph and not args.profile:
        parser.error("--profile-graph requires --profile")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    rng = random.Random(args.seed)
    cutlass = Cutlass(args.library)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    cases = range(len(SHAPES)) if args.case is None else (args.case,)
    for case in cases:
        m, n, k = SHAPES[case]
        a, w = (torch.randn((size, k), device="cuda", dtype=torch.float16) for size in (m, n))
        out = a.new_empty((m, n))
        reference = (a.double() @ w.double().T).half() if args.out else None
        raw_config = deep_splitk_config(m, n, k, sms)
        raw_config["splits"] = RAW_SPLITS[case]
        splits = PREPARED_SPLITS[case]
        prep_workspace = split_workspace_bytes(m, n, k, 64, splits)
        prep_weight = n * round_up(k, 128) * w.element_size()
        entries = {
            "torch": Method(lambda: torch.mm(a, w.T, out=out), out),
            "triton-unpacked": Method(
                partial(linear_splitk, a, w, full_k=True, out=out, **raw_config), out,
                split_workspace_bytes(m, n, k, 64, raw_config["splits"]), splits=raw_config["splits"],
            ),
            "triton-prepared": Method(prepare_deep_splitk(a, w, splits=splits, out=out), out,
                                      prep_workspace, prep_weight, splits),
        }
        with ExitStack() as plans:
            try:
                for alignment in (8, 32):
                    operands = PaddedOperands(a, w, alignment)
                    entries.update(native_methods(cutlass, plans, operands, alignment, out))
                if args.profile:
                    if args.profile not in entries:
                        parser.error("profile is not available for this shape")
                    profile(entries[args.profile].run, args.profile_graph)
                    return
                samples, errors = timings(entries, a, reference, rng)
                for name, method in entries.items():
                    times = samples[name]
                    rows.append(dict(m=m, n=n, k=k, seed=args.seed, method=name, splits=method.splits,
                                     workspace_bytes=method.workspace_bytes, staging_bytes=method.staging_bytes,
                                     graph_us=median(times), max_abs_from_fp64=errors[name],
                                     rounds_us=" ".join(f"{v:.5f}" for v in times)))
            finally:
                torch.cuda.synchronize()
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
