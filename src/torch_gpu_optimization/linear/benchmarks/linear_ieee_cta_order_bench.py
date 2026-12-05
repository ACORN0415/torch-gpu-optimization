"""Compare CTA index orders while keeping packed IEEE arithmetic fixed."""

import argparse
import csv
from functools import partial
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
from statistics import median
import subprocess

import torch
import triton
import triton.language as tl

from torch_gpu_optimization._paths import REPO_ROOT
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.linear.benchmarks.linear_ieee_cutlass_bench import shape_arg
from torch_gpu_optimization.linear.linear_ieee import _ieee_dot, _sum_partials_in_order, pack_linear_ieee_weight
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


ORDERS = ("row-column-split", "row-split-column", "column-row-split", "flat-row-column-split")
PHASES = ("complete", "producer")
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
SHAPES = (
    (12, 4224, 1024), (12, 4352, 1024), (12, 4480, 1024),
    (12, 4351, 513), (12, 4352, 513), (12, 4353, 513),
    (12, 6145, 3073), (15, 7425, 3089),
    (17, 6145, 3073), (32, 4096, 4096), (64, 8193, 4097),
    (12, 4353, 384), (32, 91, 3073),
)


@triton.jit
def _ordered_partials(a, weight, partials, m, n, k, a_pitch, w_pitch,
                      BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPAN: tl.constexpr,
                      ORDER: tl.constexpr, INTERIOR: tl.constexpr):
    x = tl.program_id(0).to(tl.int64)
    y = tl.program_id(1).to(tl.int64)
    z = tl.program_id(2).to(tl.int64)
    if ORDER == "row-column-split":
        row_tile, col_tile, split = x, y, z
    elif ORDER == "row-split-column":
        row_tile, col_tile, split = x, z, y
    elif ORDER == "column-row-split":
        row_tile, col_tile, split = y, x, z
    else:
        m_tiles = tl.cdiv(tl.cast(m, tl.int64), BM)
        n_tiles = tl.cdiv(tl.cast(n, tl.int64), BN)
        row_tile = x % m_tiles
        col_tile = x // m_tiles % n_tiles
        split = x // (m_tiles * n_tiles)

    row = row_tile * BM + tl.arange(0, BM)
    first_col = col_tile * BN
    col = first_col + tl.arange(0, BN)
    start = split * SPAN
    if INTERIOR and first_col + BN <= n:
        if start + SPAN <= k:
            acc = _ieee_dot(a, weight, row, col, m, n, k, a_pitch, w_pitch, start,
                            BM, BN, BK, SPAN, True, True, True)
        else:
            acc = _ieee_dot(a, weight, row, col, m, n, k, a_pitch, w_pitch, start,
                            BM, BN, BK, SPAN, True, True, False)
    elif INTERIOR and start + SPAN <= k:
        acc = _ieee_dot(a, weight, row, col, m, n, k, a_pitch, w_pitch, start,
                        BM, BN, BK, SPAN, True, False, True)
    else:
        acc = _ieee_dot(a, weight, row, col, m, n, k, a_pitch, w_pitch, start,
                        BM, BN, BK, SPAN, True, False, False)
    offsets = (split * m + row[:, None]) * n + col[None, :]
    tl.store(partials + offsets, acc, (row[:, None] < m) & (col[None, :] < n))


def grid_for(order, rows, columns, splits):
    if order == ORDERS[0]:
        return rows, columns, splits
    if order == ORDERS[1]:
        return rows, splits, columns
    if order == ORDERS[2]:
        return columns, rows, splits
    return rows * columns * splits, 1, 1


def check_mapping():
    for rows, columns, splits in ((1, 1, 1), (2, 3, 7), (2, 1, 19), (1, 33, 7), (7, 59, 3), (4, 65, 9)):
        target = set(product(range(rows), range(columns), range(splits)))
        for order in ORDERS:
            found = []
            for x, y, z in product(*(range(axis) for axis in grid_for(order, rows, columns, splits))):
                if order == ORDERS[0]:
                    found.append((x, y, z))
                elif order == ORDERS[1]:
                    found.append((x, z, y))
                elif order == ORDERS[2]:
                    found.append((y, x, z))
                else:
                    found.append((x % rows, x // rows % columns, x // (rows * columns)))
            assert len(found) == len(target) and set(found) == target, (order, rows, columns, splits)
    print("Four CTA orders preserve every (row tile, column tile, split) exactly once", flush=True)


def bind(a, weight, order, args, interior):
    m, k = a.shape
    n = weight.shape[0]
    splits = triton.cdiv(k, args.span)
    out = a.new_empty((m, n))
    parts = a.new_empty((splits, m, n)) if splits > 1 else out
    rows, columns = triton.cdiv(m, 16), triton.cdiv(n, args.bn)
    grid = grid_for(order, rows, columns, splits)
    if grid[0] >= 2**31 or max(grid[1:]) > 65_535 or (splits > 1 and triton.cdiv(m * n, 128) >= 2**31):
        raise ValueError(f"{order} exceeds the CUDA grid limit")
    submit = partial(_ordered_partials[grid], a, weight, parts, m, n, k, a.stride(0), weight.stride(1),
                     16, args.bn, 16, args.span, order, interior, num_warps=args.warps, num_stages=1)

    def producer():
        submit()
        return parts

    def complete():
        submit()
        if splits > 1:
            _sum_partials_in_order[(triton.cdiv(m * n, 128),)](
                parts, out, m * n, splits, 128, num_warps=4,
            )
        return out

    return {"complete": complete, "producer": producer}, out, parts


def inputs(m, n, k, dtype, distribution, pitch, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    a = torch.empty((m, k), device="cuda", dtype=torch.float32)
    weight = torch.empty((n, k), device="cuda", dtype=dtype)
    if distribution == "normal":
        a.normal_(std=k**-0.5, generator=generator)
        weight.normal_(generator=generator)
    elif distribution == "uniform":
        a.uniform_(-0.25, 0.25, generator=generator)
        weight.uniform_(-0.5, 0.5, generator=generator)
    else:
        a.zero_()
        weight.zero_()
        a[:, 0] = 1
        weight[:, 0] = -0.0
        a[::2, k // 2] = -0.5
        weight[::3, k // 2] = 1
        a[:, -1] = 0.5
        weight[:, -1] = -1
        weight[::2, -1] = math.ldexp(1.0, -24 if dtype == torch.float16 else -133)
        a[-1].zero_()
        a[-1, -1] = math.ldexp(1.0, -149)
    return a, pack_linear_ieee_weight(weight, align_columns=pitch == "aligned")


def exact(actual, expected):
    torch.testing.assert_close(actual.view(torch.int32), expected.view(torch.int32), atol=0, rtol=0)


def verify_and_capture(methods, a, weight, args):
    columns = torch.linspace(0, weight.shape[0] - 1, min(weight.shape[0], 64), dtype=torch.int64,
                             device=weight.device)
    expected = a.double() @ weight[columns].double().T
    complete_graphs = {}
    for name, (run, out, parts) in methods.items():
        parts.fill_(float("nan"))
        out.fill_(float("nan"))
        run["complete"]()
        torch.testing.assert_close(out[:, columns].double(), expected, atol=4e-6, rtol=3e-5)
        if parts.isnan().any().item():
            raise AssertionError(f"{name} left an unwritten partial")
        _, ref_out, ref_parts = methods[ORDERS[0]]
        exact(out, ref_out)
        exact(parts, ref_parts)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        run["complete"]()
        torch.cuda.synchronize()
        if torch.cuda.max_memory_allocated() != before:
            raise AssertionError(f"{name} allocated a tensor during a warmed call")
        complete_graphs[name] = capture(partial(repeat, run["complete"], args.calls))[0]

    a.neg_()
    for name, (_, out, parts) in methods.items():
        parts.fill_(float("nan"))
        out.fill_(float("nan"))
        complete_graphs[name].replay()
        torch.testing.assert_close(out[:, columns].double(), -expected, atol=4e-6, rtol=3e-5)
        if parts.isnan().any().item():
            raise AssertionError(f"{name} graph left an unwritten partial")
        exact(out, ref_out)
        exact(parts, ref_parts)
    return complete_graphs


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=ORDERS)
    parser.add_argument("--check-mapping", action="store_true")
    parser.add_argument("--shapes", type=shape_arg, nargs="+", default=SHAPES)
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=tuple(DTYPES))
    parser.add_argument("--seeds", type=int, nargs="+", default=(1, 2, 3))
    parser.add_argument("--pitches", choices=("aligned", "tight"), nargs="+", default=("aligned",))
    parser.add_argument("--distributions", choices=("normal", "uniform", "stress"), nargs="+", default=("normal",))
    parser.add_argument("--phases", choices=PHASES, nargs="+", default=PHASES)
    parser.add_argument("--mask", choices=("interior", "all"), default="interior",
                        help="Apply the same interior specialization or fully masked path to all methods")
    parser.add_argument("--span", type=int, choices=(128, 256, 512, 1024, 2048), default=512)
    parser.add_argument("--bn", type=int, choices=(32, 64, 128), default=128)
    parser.add_argument("--warps", type=int, choices=(2, 4), default=2)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--order-seed", type=int, default=1349)
    args = parser.parse_args()
    if args.check_mapping:
        check_mapping()
        return
    if (args.out is None) == (args.profile is None) or min(args.calls, args.rounds) < 1:
        parser.error("select CSV or profiler mode with positive rounds and calls")
    strata = (args.shapes, args.dtypes, args.seeds, args.distributions, args.pitches)
    if args.profile and any(len(values) != 1 for values in (*strata, args.phases)):
        parser.error("profiling takes a single shape, dtype, seed, pitch, distribution and phase")
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    rng = random.Random(args.order_seed)
    cases = list(product(*strata))
    rng.shuffle(cases)
    records = []
    for ((m, n, k), dtype, seed, distribution, pitch) in cases:
        a, weight = inputs(m, n, k, DTYPES[dtype], distribution, pitch, seed)
        interior = args.mask == "interior"
        orders = (args.profile,) if args.profile else ORDERS
        methods = {name: bind(a, weight, name, args, interior) for name in orders}
        if args.profile:
            run = methods[args.profile][0][args.phases[0]]
            run()
            torch.cuda.synchronize()
            profile(run, True)
            return
        complete_graphs = verify_and_capture(methods, a, weight, args)
        for phase in args.phases:
            if phase == "complete":
                graphs = complete_graphs
            else:
                graphs = {name: capture(partial(repeat, run[phase], args.calls))[0]
                          for name, (run, _, _) in methods.items()}
                reference_partials = methods[ORDERS[0]][2].clone()
                for name, graph in graphs.items():
                    partials = methods[name][2]
                    partials.fill_(float("nan"))
                    graph.replay()
                    exact(partials, reference_partials)
                del reference_partials
            names = list(graphs)
            measurements = {name: [] for name in names}
            for _ in range(args.rounds):
                rng.shuffle(names)
                for name in names:
                    measurements[name].append(timed_replay(graphs[name], args.calls))
            rows, columns, splits = triton.cdiv(m, 16), triton.cdiv(n, args.bn), triton.cdiv(k, args.span)
            for name, times in measurements.items():
                records.append(dict(m=m, n=n, k=k, dtype=dtype, seed=seed, distribution=distribution, method=name,
                                    phase=phase, pitch=weight.stride(1), interior=interior, bn=args.bn, bk=16,
                                    warps=args.warps, span=args.span, row_tiles=rows, column_tiles=columns,
                                    splits=splits, ctas=rows * columns * splits, sm_count=gpu.multi_processor_count,
                                    scratch_bytes=4 * m * n * splits if splits > 1 else 0, temporary_bytes=0,
                                    median_us=median(times),
                                    rounds_us=" ".join(f"{value:.5f}" for value in times)))
        print(f"{m}x{n}x{k} {dtype} {pitch} {seed=} {distribution} passed", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    paths = Path(__file__), REPO_ROOT / "src/torch_gpu_optimization/linear/linear_ieee.py"
    settings = {key: value for key, value in vars(args).items() if key != "out"}
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        source_sha256={str(path.resolve().relative_to(REPO_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in paths},
        gpu=gpu.name, compute_capability=(gpu.major, gpu.minor), sm_count=gpu.multi_processor_count,
        l2_bytes=getattr(gpu, "L2_cache_size", None), torch=str(torch.__version__), triton=triton.__version__,
        **settings,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
