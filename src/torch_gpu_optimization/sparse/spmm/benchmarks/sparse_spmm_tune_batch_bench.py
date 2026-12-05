"""Measure CSR SpMM tuning with different CUDA graph batch sizes."""

import argparse
import csv
from functools import partial
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from torch_gpu_optimization._historical import historical_builtins

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import sample
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm_tune import _spmm_candidates, tune_csr_spmm
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_tilespmm_compare_bench import inputs_like_tilespmm


MODES = {
    "single": dict(rounds=5, replays=50, products_per_graph=1),
    "bundled": dict(rounds=5, replays=50, products_per_graph=10),
    "quick-single": dict(rounds=3, replays=20, products_per_graph=1),
    "quick": dict(rounds=3, replays=20, products_per_graph=10),
}


def load_reference(path):
    spec = importlib.util.spec_from_file_location("spmm_tune_reference", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    module.__dict__["__builtins__"] = historical_builtins({
        "sparse_spmm_hybrid": "torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid",
        "sparse_spmm_packed": "torch_gpu_optimization.sparse.spmm.sparse_spmm_packed",
    })
    spec.loader.exec_module(module)
    return module.tune_csr_spmm


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=1)
    parser.add_argument("--width", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--profile", choices=("reference", *MODES))
    args = parser.parse_args()
    if args.profile == "reference" and args.baseline is None:
        parser.error("profiling the original tuner requires --baseline")
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    offsets, columns, _, shape = load_matrix(args.matrix)
    values, dense = inputs_like_tilespmm(columns.numel(), shape[1], args.width)
    methods = {name: partial(tune_csr_spmm, offsets, columns, values, dense, **options)
               for name, options in MODES.items()}
    if args.baseline:
        ref = load_reference(args.baseline)
        methods["reference"] = partial(ref, offsets, columns, values, dense)
    methods["single"]()  # Compile the same candidate kernels before measuring.
    torch.cuda.synchronize()
    metadata = dict(
        matrix=args.matrix.name, phase=args.phase, width=args.width, rows=shape[0], columns=shape[1],
        nnz=columns.numel(), modes=MODES, profile=args.profile, gpu=torch.cuda.get_device_name(),
        baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest() if args.baseline else None,
        torch=str(torch.__version__),
        source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).resolve().parent).strip(),
    )
    if args.profile:
        torch.cuda.profiler.start()
        try:
            method = methods[args.profile]()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        metadata["selected"] = method.method
        metadata["candidates"] = len(method.timings_us)
        (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
        return

    test_dense = dense.flip(1).neg_()
    with torch.sparse.check_sparse_tensor_invariants():
        cpu_csr = torch.sparse_csr_tensor(offsets, columns, values.cpu().double(), size=shape)
    expected = (cpu_csr @ test_dense.cpu().double()).cuda().float()
    output = torch.empty_like(expected)
    event_start = torch.cuda.Event(enable_timing=True)
    event_end = torch.cuda.Event(enable_timing=True)
    controls = _spmm_candidates(offsets, columns, values, args.width)
    names = tuple(methods)
    with (args.out / "tune.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("mode", "trial", "wall_ms", "selected", "peak_bytes", "retained_bytes"))
        for trial in range(3):
            pivot = (trial + args.phase) % len(names)
            for name in names[pivot:] + names[:pivot]:
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                started = perf_counter()
                selected = methods[name]()
                torch.cuda.synchronize()
                writer.writerow((name, trial, round((perf_counter() - started) * 1000, 4), selected.method,
                                 torch.cuda.max_memory_allocated() - before,
                                 torch.cuda.memory_allocated() - before))
                output.fill_(float("nan"))
                torch.testing.assert_close(selected(test_dense, out=output), expected, atol=0, rtol=0)
                del selected
    graphs = {}
    for name, fn in controls.items():
        fn(test_dense, out=output)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn(test_dense, out=output)
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        graphs[name] = graph
    names = tuple(graphs)
    with (args.out / "holdout.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("method", "round", "graph_us"))
        for round_id in range(9):
            pivot = (round_id + args.phase) % len(names)
            for name in names[pivot:] + names[:pivot]:
                graphs[name].replay()
                us = sample(graphs[name].replay, "graph-gpu", 50, event_start, event_end)
                writer.writerow((name, round_id, round(us, 4)))
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
