"""Compare fixed-plan FP16 SpMM with the official TileSpMM runner."""

import argparse
import csv
import ctypes
from functools import partial
import json
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.io import mmwrite
import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import sample
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import (group_empty_spmm_rows, hybrid_spmm, make_spmm_tiles,
                                pack_spmm_residual_rows, prepare_spmm_weights)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm_packed import PackedSpMMRows, make_packed_spmm_rows, packed_csr_spmm
from torch_gpu_optimization.sparse.spmm.native.configure_tilespmm_benchmark import PIN


NATIVE_FIELDS = (
    "matrix", "rows", "columns", "nnz", "width", "tiles64", "tiles16", "tiles8",
    "gamma", "delta", "threshold64", "threshold16", "threshold8", "tilespmm_prepare_ms",
    "tilespmm_ms", "tilespmm_tflops", "cusparse_prepare_ms", "cusparse_ms", "cusparse_tflops",
)
TRITON_METHODS = ("triton-compact", "triton-prepared", "triton-csr")
PACKED_OPTIONS = {
    "triton-pack4-r4": (4, 4, 1),
    "triton-pack4-r8": (4, 8, 2),
    "triton-pack4-r8-w1": (4, 8, 1),
    "triton-pack8-r4": (8, 4, 2),
    "triton-pack16-r2": (16, 2, 1),
    "triton-pack16-r4": (16, 4, 1),
}
PACKED_CONTROL = "triton-pack-control-w1"
HYBRID_PACKED_OPTIONS = {
    "triton-hybrid-pack4-r8": (4, 8, None),
    "triton-hybrid-pack8-r4": (8, 4, None),
    "triton-hybrid-pack16-r4": (16, 4, None),
    "triton-hybrid-pack16-r4-split": (16, 4, 1),
}
HYBRID_SPLIT_CONTROL = "triton-hybrid-control-split"


def inputs_like_tilespmm(nnz, columns, width):
    """Reproduce the pinned Linux C runtime's positive integer operand draws."""
    libc = ctypes.CDLL(None)
    libc.srand.argtypes = [ctypes.c_uint]
    libc.srand.restype = None
    libc.rand.restype = ctypes.c_int
    libc.srand(1325)
    data = np.fromiter((1 + libc.rand() % 3 for _ in range(nnz + columns * width)),
                       dtype=np.float16, count=nnz + columns * width)
    values, dense = torch.from_numpy(data[:nnz]), torch.from_numpy(data[nnz:].reshape(columns, width))
    return values.cuda(), dense.cuda()


def run_native(executable, mtx, shape, nnz, width, out, profile):
    env = dict(os.environ, TILESPMM_MEASURE_PRODUCT="1")
    env.pop("TILESPMM_PROFILE_PRODUCT", None)
    if profile:
        env["TILESPMM_PROFILE_PRODUCT"] = "1"
    result = subprocess.run([str(executable.resolve()), "-d", "0", str(mtx.resolve()), str(width)],
                            cwd=out, env=env, check=False, capture_output=True, text=True)
    (out / "native.log").write_text((result.stdout + result.stderr).replace(str(mtx.resolve()), mtx.name))
    result.check_returncode()
    if "TileSpMM complete-product graph output copied for validation." not in result.stdout:
        raise RuntimeError("Native binary does not report instrumented complete-product graph timing")
    if "Check... PASS!" not in result.stdout:
        raise RuntimeError("Native correctness check did not pass. See native.log.")
    with (out / "TileSpMM-FP16.csv").open() as stream:
        row = list(csv.DictReader(stream, fieldnames=NATIVE_FIELDS))[-1]
    if tuple(map(int, (row["rows"], row["columns"], row["nnz"], row["width"]))) != (*shape, nnz, width):
        raise RuntimeError("Native matrix dimensions differ from the PyTorch CSR input")
    row["matrix"] = mtx.name
    return row


@torch.inference_mode()
def check_packed_spmm():
    degrees = torch.tensor([0, 1, 4, 5, 17, 2, 0, 19, 9], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), degrees.cumsum(0, dtype=torch.int32)))
    cols = torch.cat([torch.arange(length, dtype=torch.int32) for length in degrees.tolist()])
    cpu = sparse.csr_matrix((((np.arange(cols.numel()) + 2) % 7 - 3).astype(np.float64),
                             cols.numpy(), offsets.numpy()), shape=(degrees.numel(), 19))
    offsets_dev, cols_dev = offsets.cuda(), cols.cuda()
    backing = torch.arange(19 * 44, device="cuda").reshape(19, 44).remainder(5) - 2
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        values = torch.from_numpy(cpu.data).cuda().to(dtype)
        dense = backing.to(dtype)[:, :37]
        expected = torch.from_numpy(cpu @ dense.cpu().double().numpy()).to(device="cuda", dtype=dtype)
        for limit in (2, 4, 8, 16):
            plan = make_packed_spmm_rows(offsets, max_short=limit).to("cuda")
            run = partial(packed_csr_spmm, offsets_dev, cols_dev, values, dense, plan,
                          rows_per_cta=4, block_n=32, output_dtype=dtype)
            torch.testing.assert_close(run(), expected, atol=0, rtol=0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = run()
            dense.neg_()
            output.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(output, -expected, atol=0, rtol=0)
            dense.neg_()
        try:
            packed_csr_spmm(offsets_dev, cols_dev[:-1], values[:-1], dense, plan)
        except ValueError as error:
            assert "packed row plan" in str(error)
        else:
            raise AssertionError("Expected truncated CSR arrays to be rejected")
        empty_offsets = torch.zeros(4, dtype=torch.int32)
        plan = make_packed_spmm_rows(empty_offsets).to("cuda")
        empty = packed_csr_spmm(empty_offsets.cuda(), cols_dev[:0], values[:0], dense, plan)
        torch.testing.assert_close(empty, torch.zeros_like(empty), atol=0, rtol=0)
    print("Packed CSR: short/long/empty rows, odd width, pitched features and changed-input replay passed")


@torch.inference_mode()
def check_packed_residual():
    degrees = torch.tensor([32] * 16 + [70, 1, 4, 9, 0, 2, 0], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), degrees.cumsum(0, dtype=torch.int32)))
    cols = torch.cat([torch.arange(length, dtype=torch.int32) for length in degrees.tolist()])
    cpu = sparse.csr_matrix((((np.arange(cols.numel()) + 2) % 7 - 3).astype(np.float64),
                             cols.numpy(), offsets.numpy()), shape=(degrees.numel(), 70))
    device_offsets, device_cols = offsets.cuda(), cols.cuda()
    original = make_spmm_tiles(offsets, cols, compact=True)
    assert original.bases.numel() == 1
    plan = pack_spmm_residual_rows(offsets, original, max_short=4, rows_per_cta=2).to("cuda")
    assert plan.short_count == 3 and plan.tiles.empty_rows.numel() == 2
    bias = torch.arange(37, device="cuda", dtype=torch.float32).remainder(5) - 2
    for dtype in (torch.float16, torch.bfloat16):
        values = torch.from_numpy(cpu.data).to(device="cuda", dtype=dtype)
        dense = ((torch.arange(70 * 44, device="cuda").reshape(70, 44) % 5) - 2).to(dtype)[:, :37]
        expected = torch.from_numpy(cpu @ dense.cpu().double().numpy()).cuda().float()
        prepared = prepare_spmm_weights(device_offsets, values, plan)
        try:
            prepare_spmm_weights(device_offsets, values[:-1], plan)
        except ValueError as error:
            assert "entry count" in str(error)
        else:
            raise AssertionError("Expected packed-weight preparation to reject truncated values")
        for selected in (plan, prepared):
            for residual_warps in (None, 1):
                run = partial(hybrid_spmm, device_offsets, device_cols, values, dense, selected,
                              residual_warps=residual_warps, block_n=32, small_tail=True,
                              output_alignment=16, bias=bias, relu=True, output_dtype=dtype)
                torch.testing.assert_close(run(), (expected + bias).relu().to(dtype), atol=0, rtol=0)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = run()
                dense.neg_()
                output.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(output, (-expected + bias).relu().to(dtype), atol=0, rtol=0)
                dense.neg_()
    print("Hybrid packed residual: Tensor Core/short/long/empty rows, bias, ReLU, tails, packed weights and replay passed")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--phase", type=int, default=1)
    parser.add_argument("--profile", choices=("native", *TRITON_METHODS, *PACKED_OPTIONS,
                                              PACKED_CONTROL, *HYBRID_PACKED_OPTIONS, HYBRID_SPLIT_CONTROL))
    parser.add_argument("--packed-sweep", action="store_true")
    parser.add_argument("--hybrid-packed-sweep", action="store_true")
    args = parser.parse_args()
    if args.profile in (*PACKED_OPTIONS, PACKED_CONTROL) and not args.packed_sweep:
        parser.error("the selected profile requires --packed-sweep")
    if args.profile in (*HYBRID_PACKED_OPTIONS, HYBRID_SPLIT_CONTROL) and not args.hybrid_packed_sweep:
        parser.error("the selected profile requires --hybrid-packed-sweep")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    offsets, columns, _, shape = load_matrix(args.matrix)
    csr = sparse.csr_matrix((np.ones(columns.numel(), dtype=np.int8), columns.numpy(), offsets.numpy()),
                            shape=shape)
    mtx = args.out / "pattern.mtx"
    mmwrite(mtx, csr, symmetry="general")
    native = None
    if args.profile in (None, "native"):
        native = run_native(args.native, mtx, shape, columns.numel(), args.width, args.out, args.profile)
        with (args.out / "native.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=NATIVE_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerow(native)
        if args.profile:
            return

    values, dense = inputs_like_tilespmm(columns.numel(), shape[1], args.width)
    offsets_dev, columns_dev = offsets.cuda(), columns.cuda()
    torch.cuda.synchronize()
    start_plan = perf_counter()
    cpu_plan = group_empty_spmm_rows(offsets, make_spmm_tiles(offsets, columns, minimum=0.125,
                                                             cluster=True, compact=True))
    plan = cpu_plan.to("cuda")
    torch.cuda.synchronize()
    plan_ms = (perf_counter() - start_plan) * 1000
    start_pack = perf_counter()
    packed = prepare_spmm_weights(offsets_dev, values, plan)
    torch.cuda.synchronize()
    pack_ms = (perf_counter() - start_pack) * 1000
    nonempty = offsets.diff() != 0
    pure_csr = plan._replace(bases=plan.bases[:0], neighbors=plan.neighbors[:0], mapping=plan.mapping[:0],
                             tile_rows=plan.tile_rows[:0],
                             residual=torch.where(nonempty)[0].int().cuda(),
                             empty_rows=torch.where(~nonempty)[0].int().cuda())
    run = partial(hybrid_spmm, offsets_dev, columns_dev, values, dense, num_warps=2,
                  block_n=min(64, args.width))
    methods = dict(zip(TRITON_METHODS, (partial(run, plan), partial(run, packed), partial(run, pure_csr)),
                       strict=True))
    packed_rows = {}
    packed_plan_ms = {}
    if args.packed_sweep:
        stream = partial(packed_csr_spmm, offsets_dev, columns_dev, values, dense,
                         block_n=min(64, args.width))
        for name, (limit, row_tile, warps) in PACKED_OPTIONS.items():
            if limit not in packed_rows:
                torch.cuda.synchronize()
                plan_started = perf_counter()
                packed_rows[limit] = make_packed_spmm_rows(offsets, max_short=limit).to("cuda")
                torch.cuda.synchronize()
                packed_plan_ms[limit] = (perf_counter() - plan_started) * 1000
            methods[name] = partial(stream, packed_rows[limit], rows_per_cta=row_tile, num_warps=warps)
        control = PackedSpMMRows(torch.cat((pure_csr.residual, pure_csr.empty_rows)),
                                 0, pure_csr.residual.numel(), 16, columns.numel())
        methods[PACKED_CONTROL] = partial(stream, control, rows_per_cta=2, num_warps=1)
    hybrid_residual = {}
    if args.hybrid_packed_sweep:
        methods[HYBRID_SPLIT_CONTROL] = partial(run, plan, residual_warps=1)
        for name, (limit, rows_per_cta, residual_warps) in HYBRID_PACKED_OPTIONS.items():
            recipe = pack_spmm_residual_rows(offsets, cpu_plan, max_short=limit,
                                             rows_per_cta=rows_per_cta).to("cuda")
            hybrid_residual[name] = recipe.short_count
            methods[name] = partial(run, recipe, residual_warps=residual_warps)
    # Integer products sum exactly for these fixtures even in FP32; use CPU
    # FP64 sparse multiplication as an independently accumulated reference.
    csr = csr.astype(np.float64)
    csr.data[:] = values.cpu().numpy()
    expected = torch.from_numpy(csr @ dense.cpu().double().numpy()).cuda().float()
    for name, method in methods.items():
        torch.testing.assert_close(method(), expected, atol=0, rtol=0, msg=lambda s: f"{name}: {s}")
    graphs = {}
    output_buffers = {}
    for name, method in methods.items():
        if args.profile is not None and name != args.profile:
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output_buffers[name] = method()
        graphs[name] = graph
    dense.neg_()
    for name, graph in graphs.items():
        output = output_buffers[name]
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, -expected, atol=0, rtol=0, msg=lambda s: f"{name} replay: {s}")
    dense.neg_()

    repo = Path(__file__).resolve().parent
    meta = dict(source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=repo).strip(),
                matrix=args.matrix.name, phase=args.phase, rows=shape[0], columns=shape[1],
                nnz=columns.numel(), width=args.width, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), native_pin=PIN, native_clock="graph-gpu",
                native_matrix_checked=native is not None, libc=platform.libc_ver(), tiled_rows=(
                    shape[0] - plan.residual.numel() - plan.empty_rows.numel()),
                plan_bytes=sum(x.numel() * x.element_size() for x in plan),
                plan_ms=plan_ms, cold_pack_ms=pack_ms,
                packed_plan_ms=packed_plan_ms,
                hybrid_packed_short_rows=hybrid_residual,
                packed_short_rows={limit: row_plan.short_count for limit, row_plan in packed_rows.items()},
                packed_plan_bytes=4 * shape[0] if packed_rows else 0)
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    if args.profile:
        graph = graphs[args.profile]
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for _ in range(32):
                graph.replay()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return

    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = list(methods)
    with (args.out / "latency.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "clock", "round", "us"))
        for clock in ("graph-gpu", "eager-wall"):
            for round_id in range(9):
                pivot = (round_id + args.phase) % len(names)
                for name in names[pivot:] + names[:pivot]:
                    invoke = graphs[name].replay if clock == "graph-gpu" else methods[name]
                    writer.writerow((name, clock, round_id, round(sample(invoke, clock, 50, start, end), 4)))
    mtx.unlink()


if __name__ == "__main__":
    main()
