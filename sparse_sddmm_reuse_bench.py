"""Measure query block reuse across static CSR SDDMM tiles."""

import argparse
import csv
import random
import statistics
from time import perf_counter

import torch
import triton

from sparse_sddmm_hybrid import make_hybrid_plan, make_row_pairs, sampled_dot_hybrid
from sparse_weight_residual_tune import capture, measure


def make_mask(size, pattern, seed):
    rng = torch.Generator().manual_seed(seed)
    groups = (size + 15) // 16
    offsets, columns = [0], []
    for block in range(groups):
        if pattern == "singleton":
            active = torch.tensor([block])
        elif pattern == "band":
            active = (torch.arange(min(8, groups)) + block - 4) % groups
        else:
            degree = (1, 3, 6, 8)[block % 4] if pattern == "uneven" else 5
            active = torch.randperm(groups, generator=rng)[:min(degree, groups)]
        keys = (active[:, None] * 16 + torch.arange(16)).flatten()
        keys = keys[keys < size]
        for _ in range(min(16, size - block * 16)):
            cols = keys
            if pattern in ("mixed", "uneven"):
                cols = torch.cat((keys, torch.randint(size, (8,), generator=rng)))
            cols = cols.unique(sorted=True).int()
            columns.append(cols)
            offsets.append(offsets[-1] + cols.numel())
    return torch.tensor(offsets, dtype=torch.int32), torch.cat(columns)


def reference(a, b, rows, cols):
    return torch.cat([
        (a[r].double() * b[c].double()).sum(dim=1).float()
        for r, c in zip(rows.split(32768), cols.split(32768))
    ])


def check_edges():
    for dtype in (torch.float16, torch.bfloat16):
        offsets, cols = make_mask(35, "mixed", 11)
        rows = torch.arange(35).repeat_interleave(offsets.diff()).cuda()
        order = torch.arange(34, -1, -1, dtype=torch.int32)
        a, b = (torch.randn(35, 73, device="cuda", dtype=dtype) for _ in range(2))
        for permutations in ({}, {"row_order": order, "col_order": order}):
            cpu_plan = make_hybrid_plan(offsets, cols, (35, 35), minimum=32, **permutations)
            cpu_pairs = make_row_pairs(cpu_plan)
            assert (cpu_pairs[:, 1] >= 0).any() and (cpu_pairs[:, 1] < 0).any()
            assert cpu_plan.tail_rows.numel()
            pairs = cpu_pairs.cuda()
            plan = cpu_plan.to("cuda")
            fn = lambda: sampled_dot_hybrid(a, b, plan, pairs=pairs)
            expected = reference(a, b, rows, cols.cuda())
            torch.testing.assert_close(fn(), expected, atol=3e-5, rtol=3e-5)
            graph, out = capture(fn)
            a.neg_()
            graph.replay()
            torch.testing.assert_close(out, -expected, atol=3e-5, rtol=3e-5)
            torch.testing.assert_close(out, sampled_dot_hybrid(a, b, plan), atol=3e-5, rtol=3e-5)
        # Select a deliberately sparse pattern so no dense tiles enter the schedule.
        sparse_offsets = torch.arange(36, dtype=torch.int32)
        sparse_cols = torch.arange(35, dtype=torch.int32)
        all_tail = make_hybrid_plan(sparse_offsets, sparse_cols, (35, 35), minimum=256)
        pairs = make_row_pairs(all_tail).cuda()
        assert pairs.shape == (0, 2)
        result = sampled_dot_hybrid(a, b, all_tail.to("cuda"), pairs=pairs)
        torch.testing.assert_close(result, (a.double() * b.double()).sum(1).float(),
                                   atol=3e-5, rtol=3e-5)

    offsets, cols = make_mask(115, "uneven", 7)
    order = torch.arange(114, -1, -1, dtype=torch.int32)
    rows = torch.arange(115).repeat_interleave(offsets.diff()).cuda()
    for kwargs in ({}, {"row_order": order, "col_order": order}):
        cpu_plan = make_hybrid_plan(offsets, cols, (115, 115), minimum=128, **kwargs)
        groups = make_row_pairs(cpu_plan, max_tiles=4)
        assert set((groups >= 0).sum(1).tolist()) == {1, 2, 4}
        assert cpu_plan.tail_rows.numel()
        plan = cpu_plan.to("cuda")
        gpu_groups = groups.cuda()
        for dtype in (torch.float16, torch.bfloat16):
            left, right = (torch.randn(115, 73, device="cuda", dtype=dtype) for _ in range(2))
            expected = reference(left, right, rows, cols.cuda())
            fn = lambda: sampled_dot_hybrid(left, right, plan, pairs=gpu_groups)
            torch.testing.assert_close(fn(), expected, atol=4e-5, rtol=4e-5)
            graph, out = capture(fn)
            left.neg_()
            graph.replay()
            torch.testing.assert_close(out, -expected, atol=4e-5, rtol=4e-5)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out")
    parser.add_argument("--size", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--profile", choices=("independent", "paired", "quad"))
    parser.add_argument("--quads", action="store_true")
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("select exactly one of --out and --profile")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if not args.profile:
        check_edges()
    row_data = []
    order = random.Random(args.seed)
    patterns = ("band",) if args.profile else ("singleton", "band", "mixed")
    if args.quads and not args.profile:
        patterns += ("uneven",)
    for pattern in patterns:
        offsets, cols = make_mask(args.size, pattern, args.seed)
        cpu_plan = make_hybrid_plan(offsets, cols, (args.size, args.size))
        start = perf_counter()
        cpu_pairs = make_row_pairs(cpu_plan)
        pair_build_us = (perf_counter() - start) * 1e6
        plan = cpu_plan.to("cuda")
        pairs = cpu_pairs.cuda()
        combined = (cpu_pairs[:, 1] >= 0).sum().item()
        quads = None
        if args.quads or args.profile == "quad":
            start = perf_counter()
            cpu_quads = make_row_pairs(cpu_plan, max_tiles=4)
            quad_build_us = (perf_counter() - start) * 1e6
            quads = cpu_quads.cuda()
            quad_count = (cpu_quads[:, 2] >= 0).sum().item()
            quad_pairs = (cpu_quads[:, 1] >= 0).sum().item() - quad_count
        rows = torch.arange(args.size).repeat_interleave(offsets.diff()).cuda()
        gpu_cols = cols.cuda()
        for width in ((128,) if args.profile else (64, 128)):
            a, b = (torch.randn(args.size, width, device="cuda", dtype=torch.bfloat16) for _ in range(2))
            methods = {
                "independent": lambda: sampled_dot_hybrid(a, b, plan),
                "paired": lambda: sampled_dot_hybrid(a, b, plan, pairs=pairs),
            }
            if quads is not None:
                methods["quad"] = lambda: sampled_dot_hybrid(a, b, plan, pairs=quads)
            if args.profile:
                fn = methods[args.profile]
                fn()
                torch.cuda.synchronize()
                torch.cuda.cudart().cudaProfilerStart()
                try:
                    for _ in range(32):
                        fn()
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.cudart().cudaProfilerStop()
                return
            expected = reference(a, b, rows, gpu_cols)
            runners = {}
            for name, fn in methods.items():
                torch.testing.assert_close(fn(), expected, atol=4e-5, rtol=4e-5)
                runners[name] = capture(fn)
            b.neg_()
            for graph, out in runners.values():
                graph.replay()
                torch.testing.assert_close(out, -expected, atol=4e-5, rtol=4e-5)
                for _ in range(10):
                    graph.replay()
            timings = {name: [] for name in methods}
            names = list(methods)
            for _ in range(7):
                order.shuffle(names)
                for name in names:
                    timings[name].append(measure(runners[name][0]))
            for name in methods:
                row_data.append(dict(size=args.size, seed=args.seed, pattern=pattern, width=width,
                                     method=name, samples=cols.numel(), tiles=plan.blocks.shape[0],
                                     pairs=(quad_pairs if name == "quad" else combined if name == "paired" else 0),
                                     tail=plan.tail_rows.numel(), plan_bytes=plan.nbytes,
                                     quads=quad_count if name == "quad" else 0,
                                     schedule_programs=(quads.shape[0] if name == "quad" else
                                                        pairs.shape[0] if name == "paired" else plan.blocks.shape[0]),
                                     pair_bytes=(quads.nbytes if name == "quad" else
                                                 pairs.nbytes if name == "paired" else 0),
                                     pair_build_us=(quad_build_us if name == "quad" else
                                                    pair_build_us if name == "paired" else 0),
                                     graph_us=statistics.median(timings[name]),
                                     rounds_us=" ".join(f"{v:.4f}" for v in timings[name]),
                                     gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                                     triton=triton.__version__))
    with open(args.out, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row_data[0]))
        writer.writeheader()
        writer.writerows(row_data)


if __name__ == "__main__":
    main()
