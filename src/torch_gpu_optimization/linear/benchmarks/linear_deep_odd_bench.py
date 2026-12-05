"""Separate split count, tail masking and row alignment on odd deep-K linear."""
import argparse
import csv
from functools import partial
import random
from statistics import median
from time import perf_counter_ns

import torch

from torch_gpu_optimization.linear.linear_splitk import deep_splitk_config, linear_splitk, pack_linear_rows, prepare_deep_splitk
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture, measure


SHAPES = ((3, 255, 32771), (1, 191, 65539), (5, 513, 24579), (12, 1025, 12291))
LAYOUTS = ("original", "full", "weight", "weight-full", "both-full", "both-copy-full")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=range(len(SHAPES)), type=int)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out")
    parser.add_argument("--profile")
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or (args.profile and args.case is None):
        parser.error("select --out or --case with --profile")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    rng = random.Random(args.seed)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    shapes = SHAPES if args.case is None else (SHAPES[args.case],)
    for m, n, k in shapes:
        a, w = (torch.randn((size, k), device="cuda", dtype=torch.float16) for size in (m, n))
        out = a.new_empty((m, n))
        packed_a = pack_linear_rows(a)
        packed_w = pack_linear_rows(w)
        pack_us = None
        pack_setup_us = None
        if args.out:
            pack_graph, _ = capture(lambda: packed_w.copy_(w))
            pack_us = measure(pack_graph)
            samples = []
            for _ in range(7):
                torch.cuda.synchronize()
                start = perf_counter_ns()
                prepared_weight = pack_linear_rows(w)
                torch.cuda.synchronize()
                samples.append((perf_counter_ns() - start) / 1000)
                del prepared_weight
            pack_setup_us = median(samples)
        config = deep_splitk_config(m, n, k, sms)
        policy = config["splits"]
        splits = sorted({policy, min(policy * 2, 128), max(policy // 2, 1)})
        def copy_and_run(run):
            packed_a.copy_(a)
            return run()
        variants = {"torch": (lambda: torch.mm(a, w.T, out=out), 0, 0)}
        weight_bytes = packed_w.untyped_storage().nbytes()
        both_bytes = weight_bytes + packed_a.untyped_storage().nbytes()
        variants["torch-weight"] = lambda: torch.mm(a, packed_w.T, out=out), 0, weight_bytes
        variants["torch-both"] = lambda: torch.mm(packed_a, packed_w.T, out=out), 0, both_bytes
        variants["torch-both-copy"] = (
            lambda: copy_and_run(lambda: torch.mm(packed_a, packed_w.T, out=out)), 0, both_bytes
        )
        for parts in splits:
            config["splits"] = parts
            for layout in LAYOUTS:
                lhs = packed_a if layout.startswith("both") else a
                rhs = packed_w if layout.startswith(("weight", "both")) else w
                run = partial(linear_splitk, lhs, rhs, out=out, full_k=layout.endswith("full"), **config)
                if layout == "both-copy-full":
                    run = partial(copy_and_run, run)
                packed_bytes = sum(t.untyped_storage().nbytes() for t, raw in ((lhs, a), (rhs, w)) if t is not raw)
                variants[f"{layout}-{parts}"] = run, parts, packed_bytes
            for pack_input in (False, True):
                name = f"prepared-input-copy-{parts}" if pack_input else f"prepared-weight-{parts}"
                run = prepare_deep_splitk(a, w, out=out, splits=parts, pack_input=pack_input)
                variants[name] = run, parts, both_bytes if pack_input else weight_bytes
        if args.profile:
            if args.profile not in variants:
                parser.error("profile is not available for this shape")
            run = variants[args.profile][0]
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
            return

        ref = (a.double() @ w.double().T).half()
        graphs = {}
        errors = {}
        for name, (run, _, _) in variants.items():
            out.fill_(float("nan"))
            run()
            torch.testing.assert_close(out, ref, atol=0.125, rtol=0.002)
            errors[name] = (out.float() - ref.float()).abs().max().item()
            graphs[name], _ = capture(run)
        a.neg_()
        packed_a.neg_()
        for name, graph in graphs.items():
            out.fill_(float("nan"))
            if name.startswith(("both-copy-full", "torch-both-copy")):
                packed_a.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, -ref, atol=0.125, rtol=0.002)
            for _ in range(10):
                graph.replay()
        torch.cuda.synchronize()
        names = list(graphs)
        batches = {name: [] for name in names}
        for _ in range(7):
            rng.shuffle(names)
            for name in names:
                batches[name].append(measure(graphs[name]))
        for name, (_, parts, packed_bytes) in variants.items():
            rows.append(dict(m=m, n=n, k=k, seed=args.seed, method=name, splits=parts, policy_splits=policy,
                             packed_bytes=packed_bytes, weight_copy_us=pack_us if packed_bytes else "",
                             weight_pack_setup_us=pack_setup_us if packed_bytes else "",
                             graph_us=median(batches[name]), max_abs_from_fp64=errors[name],
                             rounds_us=" ".join(f"{v:.5f}" for v in batches[name])))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
