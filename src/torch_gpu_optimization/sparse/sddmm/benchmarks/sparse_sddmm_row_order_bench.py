"""Compare natural, RCM, adaptive bands and native BSMR row orders in one SDDMM kernel."""

import argparse
import csv
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter_ns

import numpy as np
from scipy import sparse
import torch
import triton

from torch_gpu_optimization._paths import REPO_ROOT
from torch_gpu_optimization.linear.benchmarks.linear_deep_odd_cutlass_bench import profile
from torch_gpu_optimization.linear.benchmarks.linear_gemv_reducer_bench import repeat, timed_replay
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_reorder_bench import orders
from torch_gpu_optimization.sparse.sddmm.benchmarks.sparse_sddmm_tile_tail_bench import check_output, wide_reference
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_hybrid import bind_sampled_dot_hybrid, make_hybrid_plan
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm_row_order import make_adaptive_sddmm_row_order
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_empty_runs_bench import timed_eager
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


METHODS = ("natural", "rcm", "bsmr", "adaptive-natural", "adaptive-rcm")
INPUT_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
BSMR_PIN = "2072fd187688242c978f4a452ee3ff255e4c28d7"


def csr_digest(offsets, columns, shape):
    digest = hashlib.sha256()
    for values in (shape, offsets.numpy(), columns.numpy()):
        digest.update(np.asarray(values, dtype="<i4").tobytes())
    return digest.hexdigest()


def export_order(executable, artifact, offsets, columns, shape, alpha, repeats):
    with TemporaryDirectory(prefix="bsmr-rows-") as directory:
        directory = Path(directory)
        mask, result = directory / "mask.smtx", directory / "rows.json"
        with mask.open("w", newline="\n") as stream:
            stream.write(f"{shape[0]} {shape[1]} {columns.numel()}\n")
            for values in (offsets, columns):
                stream.write(" ".join(map(str, values.tolist())) + "\n")
        outputs = []
        for _ in range(repeats):
            subprocess.run([executable.resolve(), mask, result, str(alpha)], check=True, timeout=180,
                           env={**os.environ, "OMP_NUM_THREADS": "1"})
            outputs.append(json.loads(result.read_text()))

    first = outputs[0]
    first["csr_sha256"] = csr_digest(offsets, columns, shape)
    first["elapsed_samples_ms"] = [output["elapsed_ms"] for output in outputs]
    first["distinct_permutations"] = len({tuple(output["row_order"]) for output in outputs})
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(json.dumps(first, separators=(",", ":")) + "\n")


def load_bsmr_order(artifact, offsets, columns, shape, alpha):
    record = json.loads(artifact.read_text())
    if (record["source_commit"] != BSMR_PIN or record["shape"] != list(shape)
            or record["nnz"] != columns.numel() or record["csr_sha256"] != csr_digest(offsets, columns, shape)
            or np.float32(record["alpha"]) != np.float32(alpha)):
        raise ValueError("Expected the pinned BSMR row order for this exact CSR pattern and alpha")
    elapsed = record["elapsed_samples_ms"]
    if not elapsed or not all(math.isfinite(value) and value >= 0 for value in elapsed):
        raise ValueError("Invalid BSMR row preparation timing")
    order = record["row_order"]
    if len(order) != shape[0] or any(type(row) is not int or not 0 <= row < shape[0] for row in order):
        raise ValueError("Expected zero-based row IDs for all CSR rows")
    return torch.tensor(order, dtype=torch.int32), median(elapsed)


def make_plans(offsets, columns, shape, row_orders, minimum, repeats):
    def prepare(row_order):
        return make_hybrid_plan(offsets, columns, shape, minimum=minimum, row_order=row_order,
                                tail_order="csr", panel_columns=True, compact_mapping=True,
                                compact_tail=True, tail_row_segment_size=16, tail_row_min_run=8).to("cuda")

    plans = {name: prepare(order) for name, order in row_orders.items()}
    torch.cuda.synchronize()
    samples = {name: [] for name in row_orders}
    names = list(row_orders)
    for run in range(repeats):
        for name in names[run % len(names):] + names[:run % len(names)]:
            started = perf_counter_ns()
            plan = prepare(row_orders[name])
            torch.cuda.synchronize()
            samples[name].append((perf_counter_ns() - started) / 1e6)
            del plan
    return plans, {name: median(values) for name, values in samples.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--bsmr-rows", type=Path)
    parser.add_argument("--adaptive-band", action="store_true", help="Optimize 64-row bands in natural order")
    parser.add_argument("--adaptive-rcm", action="store_true", help="Optimize 64-row bands in RCM order")
    parser.add_argument("--bsmr-exporter", type=Path, help="Generate the row artifact with the pinned exporter")
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--widths", nargs="+", type=int, default=(32, 79, 128, 257))
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--dtypes", choices=INPUT_DTYPES, nargs="+", default=tuple(INPUT_DTYPES))
    parser.add_argument("--minimum", type=int, default=64)
    parser.add_argument("--preparations", type=int, default=3)
    parser.add_argument("--order-seed", type=int, default=0, help="Offset for randomized timing order")
    parser.add_argument("--one-grid", action="store_true", help="Combine the Tensor Core and SIMT grids when eligible")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=METHODS)
    args = parser.parse_args()
    if (args.out is None) == (args.profile is None):
        parser.error("choose an output CSV or a profiler method")
    if (min(*args.widths, args.preparations, args.rounds, args.calls) < 1 or max(args.widths) > 1024
            or not 1 <= args.minimum <= 256 or not 0 <= args.alpha <= 1):
        parser.error("invalid dimensions, tile threshold, alpha or repeat counts")
    if args.profile and (args.bsmr_exporter or any(len(x) != 1 for x in (args.widths, args.seeds, args.dtypes))):
        parser.error("profiling uses one width, seed and precision and no BSMR exporter")
    if (args.bsmr_exporter or args.profile == "bsmr") and args.bsmr_rows is None:
        parser.error("the BSMR exporter and BSMR profiling require --bsmr-rows")
    if ((args.profile == "adaptive-natural" and not args.adaptive_band)
            or (args.profile == "adaptive-rcm" and not args.adaptive_rcm)):
        parser.error("enable the adaptive method before profiling it")

    torch.set_num_threads(2)
    offsets, columns, _, shape = load_matrix(args.matrix)
    if not columns.numel():
        parser.error("the row-order benchmark requires a nonempty mask")
    if args.bsmr_exporter:
        export_order(args.bsmr_exporter, args.bsmr_rows, offsets, columns, shape, args.alpha, args.preparations)
    rcm_samples = []
    for _ in range(args.preparations):
        started = perf_counter_ns()
        matrix = sparse.csr_matrix((np.ones(columns.numel(), dtype=np.int8), columns.numpy(), offsets.numpy()),
                                   shape=shape)
        rcm, _ = orders(matrix)
        rcm_samples.append((perf_counter_ns() - started) / 1e6)
    row_orders = {"natural": None, "rcm": rcm}
    row_ms = {"natural": 0, "rcm": median(rcm_samples)}
    if args.bsmr_rows is not None:
        row_orders["bsmr"], row_ms["bsmr"] = load_bsmr_order(args.bsmr_rows, offsets, columns, shape, args.alpha)
    adaptive_stats = {}
    for enabled, start in ((args.adaptive_band, "natural"), (args.adaptive_rcm, "rcm")):
        if not enabled:
            continue
        samples = []
        for _ in range(args.preparations):
            began = perf_counter_ns()
            prepared = make_adaptive_sddmm_row_order(
                offsets, columns, shape, minimum=args.minimum, initial_order=row_orders[start],
            )
            samples.append((perf_counter_ns() - began) / 1e6)
        name = f"adaptive-{start}"
        row_orders[name] = prepared.row_order
        adaptive_ms = median(samples)
        row_ms[name] = row_ms[start] + adaptive_ms
        adaptive_stats[name] = dict(
            prepare_ms=adaptive_ms, baseline_bands=prepared.baseline_bands,
            exact_bands=prepared.exact_bands, coarse_bands=prepared.coarse_bands,
            baseline_proxy=prepared.baseline_proxy, selected_proxy=prepared.selected_proxy,
        )

    torch.cuda.init()
    plans, plan_ms = make_plans(offsets, columns, shape, row_orders, args.minimum, args.preparations)
    for name, stats in adaptive_stats.items():
        for method, kind in ((name, "selected"), (name.removeprefix("adaptive-"), "baseline")):
            plan = plans[method]
            if stats[f"{kind}_proxy"] != 256 * plan.blocks.shape[0] + 4 * plan.tail_cols.numel():
                raise RuntimeError(f"Adaptive proxy does not match the {method} panel plan")
    rows_gpu = torch.arange(shape[0], dtype=torch.int32).repeat_interleave(offsets.diff()).cuda()
    cols_gpu = columns.cuda()

    records = []
    for dtype in args.dtypes:
        for width in args.widths:
            for seed in args.seeds:
                torch.manual_seed(seed)
                a, b = [torch.randn((size, width), dtype=INPUT_DTYPES[dtype], device="cuda") for size in shape]
                methods = {name: bind_sampled_dot_hybrid(a, b, plan, out=torch.empty_like(cols_gpu, dtype=torch.float32),
                                                        tail_split_features=True, tail_fuse_queues=True,
                                                        fuse_tile_tail=args.one_grid)
                           for name, plan in plans.items()}
                if args.profile:
                    method = methods[args.profile]
                    method()
                    torch.cuda.synchronize()
                    profile(method, True)
                    return

                expected, magnitudes = wide_reference(a, b, rows_gpu, cols_gpu)
                graphs, errors, temp_bytes = {}, {}, {}
                for name, method in methods.items():
                    result = method()
                    errors[name] = check_output(result, expected, magnitudes)
                    torch.cuda.synchronize()
                    allocated = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    method()
                    torch.cuda.synchronize()
                    temp_bytes[name] = torch.cuda.max_memory_allocated() - allocated
                    graphs[name] = capture(partial(repeat, method, args.calls))
                a.neg_()
                for graph, result in graphs.values():
                    result.fill_(float("nan"))
                    graph.replay()
                    check_output(result, -expected, magnitudes)

                rng = random.Random(seed + args.order_seed)
                names = list(plans)
                for clock in ("graph-gpu", "eager-wall"):
                    samples = {name: [] for name in plans}
                    for _ in range(args.rounds):
                        rng.shuffle(names)
                        for name in names:
                            elapsed = (timed_replay(graphs[name][0], args.calls) if clock == "graph-gpu"
                                       else timed_eager(methods[name], args.calls))
                            samples[name].append(elapsed)
                    for name, plan in plans.items():
                        records.append(dict(
                            matrix=args.matrix.name, rows=shape[0], cols=shape[1], nnz=plan.nnz,
                            dtype=dtype, width=width, seed=seed, method=name, clock=clock,
                            median_us=median(samples[name]), rounds_us=" ".join(f"{v:.5f}" for v in samples[name]),
                            tile_ctas=plan.blocks.shape[0], tiled_edges=plan.nnz - plan.tail_cols.numel(),
                            tail_edges=plan.tail_cols.numel(), flat_edges=plan.tail_rows.numel(),
                            row_segments=(0 if plan.tail_segments is None else
                                          plan.tail_segments.shape[0] - int(plan.tail_flat_edges is None)),
                            plan_bytes=plan.nbytes, temporary_torch_bytes=temp_bytes[name],
                            row_order_ms=row_ms[name], plan_prepare_ms=plan_ms[name],
                            fp64_max_abs_error=errors[name][0], fp64_max_error_in_eps=errors[name][1],
                        ))
                print(args.matrix.name, dtype, width, seed, "passed", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    sources = (Path(__file__), Path(__file__).parents[1] / "sparse_sddmm_hybrid.py",
               Path(__file__).parents[1] / "sparse_sddmm_row_order.py")
    args.out.with_suffix(".json").write_text(json.dumps(dict(
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
        source_sha256={str(path.resolve().relative_to(REPO_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                       for path in sources},
        matrix_sha256=hashlib.sha256(args.matrix.read_bytes()).hexdigest(),
        bsmr_rows_sha256=(hashlib.sha256(args.bsmr_rows.read_bytes()).hexdigest()
                          if args.bsmr_rows is not None else None),
        adaptive=adaptive_stats,
        row_order_sha256={name: hashlib.sha256(np.asarray(order, dtype="<i4").tobytes()).hexdigest()
                          for name, order in row_orders.items() if order is not None},
        gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
        minimum=args.minimum, one_grid=args.one_grid, alpha=args.alpha, order_seed=args.order_seed,
        rounds=args.rounds, calls=args.calls, preparations=args.preparations,
        driver=subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True,
        ).splitlines(),
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
