"""Compare natural CSR row groups and prepared SpMM on matching buffers."""

import argparse
from contextlib import ExitStack
import csv
from functools import partial
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
from statistics import median
import subprocess
from time import perf_counter_ns

import torch
import triton

from torch_gpu_optimization._paths import REPO_ROOT
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import timed_eager
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm import _csr_spmm
from torch_gpu_optimization.sparse.spmm.sparse_spmm_cusparse import cusparse_spmm, cusparse_version
from torch_gpu_optimization.sparse.spmm.sparse_spmm_packed import (
    _launch_natural_csr_spmm, make_packed_spmm_rows, natural_csr_spmm, packed_csr_spmm,
)
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
METHODS = ("natural", "csr-w1", "csr-w2", "packed", "cusparse-alg2", "cusparse-alg3-prepared")
EXACT_WIDTH_CONTROLS = ("natural-eight-cols", "natural-width-rounded")


def bind(resources, offsets, columns, values, dense, out, host_offsets,
         compare_narrow=False, compare_exact_width=False):
    rows, width = out.shape
    tile = 16 if width <= 16 else 32
    launch = _csr_spmm[(rows * triton.cdiv(width, tile),)]
    args = (offsets, columns, values, dense, out, None, None, width, width, tile, 8, 0, False, None, 0, 0, False)
    methods = {
        "natural": (partial(natural_csr_spmm, offsets, columns, values, dense, out=out), 0, 0.0),
        "csr-w1": (partial(launch, *args, num_warps=1), 0, 0.0),
        "csr-w2": (partial(launch, *args, num_warps=2), 0, 0.0),
    }
    if compare_exact_width:
        warps = 1 if width == 8 else 2
        for name, block in zip(EXACT_WIDTH_CONTROLS, (8, triton.next_power_of_2(width))):
            methods[name] = (partial(_launch_natural_csr_spmm, offsets, columns, values, dense, out, block, warps),
                             0, 0.0)
    if compare_narrow:
        methods["natural-prior"] = (partial(_launch_natural_csr_spmm, offsets, columns, values, dense, out, tile, 2),
                                    0, 0.0)
    torch.cuda.synchronize()
    start = perf_counter_ns()
    plan = make_packed_spmm_rows(host_offsets, max_short=8).to(dense.device)
    torch.cuda.synchronize()
    methods["packed"] = (partial(packed_csr_spmm, offsets, columns, values, dense, plan, out=out, block_n=tile),
                         plan.row_ids.nbytes, (perf_counter_ns() - start) / 1e3)
    for name in METHODS[-2:]:
        start = perf_counter_ns()
        run, workspace = resources.enter_context(cusparse_spmm(name, offsets, columns, values, dense, out))
        torch.cuda.synchronize()
        methods[name] = run, workspace, (perf_counter_ns() - start) / 1e3
    return methods


def sample_case(methods, out, dense, expected, args, rng):
    covers = {name: {} for name in methods}
    for name, (run, _, _) in methods.items():
        out.fill_(float("nan"))
        run()
        torch.testing.assert_close(out.double(), expected, atol=3e-5, rtol=3e-5)
        covers[name]["max_abs_error"] = (out.double() - expected).abs().max().item()
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        run()
        torch.cuda.synchronize()
        covers[name]["alloc_bytes"] = torch.cuda.max_memory_allocated() - resident
    if args.profile:
        profile(methods[args.profile][0], True)
        return
    graphs = {name: capture(partial(repeat, run, args.calls))[0] for name, (run, _, _) in methods.items()}
    dense.neg_()
    for name, graph in graphs.items():
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out.double(), -expected, atol=3e-5, rtol=3e-5)
        covers[name]["replay_max_abs_error"] = (out.double() + expected).abs().max().item()
    names = list(methods)
    for clock in ("graph-gpu", "eager-wall"):
        samples = {name: [] for name in names}
        for _ in range(args.rounds):
            rng.shuffle(names)
            for name in names:
                run = methods[name][0]
                time = timed_replay(graphs[name], args.calls) if clock == "graph-gpu" else timed_eager(run, args.calls)
                samples[name].append(time)
        for name, times in samples.items():
            _, workspace, setup_us = methods[name]
            yield dict(method=name, clock=clock, median_us=median(times), workspace_bytes=workspace,
                       setup_us=setup_us, **covers[name], rounds_us=" ".join(f"{time:.5f}" for time in times))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs="+", required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=(16, 67, 128))
    parser.add_argument("--dtypes", choices=DTYPES, nargs="+", default=tuple(DTYPES))
    parser.add_argument("--seeds", type=int, nargs="+", default=(29, 53))
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=32)
    parser.add_argument("--order-seed", type=int, default=7801)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare-narrow", action="store_true", help="Compare with the previous natural tile")
    parser.add_argument("--compare-exact-width", action="store_true", help="Compare matched eight-column and width-rounded tiles")
    parser.add_argument("--profile", choices=(*METHODS, "natural-prior", *EXACT_WIDTH_CONTROLS))
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None) or min(*args.widths, args.rounds, args.calls) < 1:
        parser.error("choose CSV output or profiling, with positive dimensions and repeat counts")
    if args.profile and any(len(x) != 1 for x in (args.matrices, args.widths, args.dtypes, args.seeds)):
        parser.error("profiling takes one matrix, width, dtype and seed")
    compare_exact = args.compare_exact_width or args.profile in EXACT_WIDTH_CONTROLS
    if compare_exact and max(args.widths) > 8:
        parser.error("exact-width comparison requires widths between one and eight")
    torch.set_num_threads(2)
    rng = random.Random(args.order_seed)
    records = []
    for path in args.matrices:
        host_offsets, host_columns, _, shape = load_matrix(path)
        rows, inner = shape
        if not rows or not inner:
            parser.error("the benchmark requires nonempty matrix dimensions")
        offsets, columns = host_offsets.cuda(), host_columns.cuda()
        groups = torch.nn.functional.pad(host_offsets.diff(), (0, -rows % 4)).reshape(-1, 4).amax(dim=1)
        short_groups = (groups <= 8).sum().item()
        empty_groups = (groups == 0).sum().item()
        for width, dtype, seed in product(args.widths, args.dtypes, args.seeds):
            generator = torch.Generator(device="cuda").manual_seed(seed)
            dense = torch.randn((inner, width), device="cuda", dtype=DTYPES[dtype], generator=generator).mul_(0.5)
            values = torch.randn(columns.shape, device="cuda", dtype=dense.dtype, generator=generator).mul_(0.5)
            out = torch.empty((rows, width), device="cuda", dtype=torch.float32)
            csr = torch.sparse_csr_tensor(offsets, columns, values.double(), size=shape)
            expected = torch.sparse.mm(csr, dense.double())
            with ExitStack() as resources:
                methods = bind(resources, offsets, columns, values, dense, out, host_offsets,
                               compare_narrow=args.compare_narrow or args.profile == "natural-prior",
                               compare_exact_width=compare_exact)
                for row in sample_case(methods, out, dense, expected, args, rng):
                    records.append(dict(matrix=path.name, rows=rows, inner=inner, nnz=columns.numel(), width=width,
                                        dtype=dtype, seed=seed, groups=groups.numel(), short_groups=short_groups,
                                        empty_groups=empty_groups, **row))
            if args.profile:
                return
            print(f"{path.name} width={width} {dtype} seed={seed}: FP64 and replay checked", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    paths = (Path(__file__).resolve(), REPO_ROOT / "src/torch_gpu_optimization/sparse/spmm/sparse_spmm_packed.py",
             REPO_ROOT / "src/torch_gpu_optimization/sparse/spmm/sparse_spmm.py")
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        source_sha256={str(path.relative_to(REPO_ROOT)): sha256(path.read_bytes()).hexdigest() for path in paths},
        matrices={path.name: sha256(path.read_bytes()).hexdigest() for path in args.matrices},
        gpu=torch.cuda.get_device_name(), compute_capability=torch.cuda.get_device_capability(),
        torch=str(torch.__version__), triton=triton.__version__, cusparse=cusparse_version(),
        widths=args.widths, dtypes=args.dtypes, seeds=args.seeds, calls=args.calls, rounds=args.rounds,
        order_seed=args.order_seed, methods=tuple(methods),
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
