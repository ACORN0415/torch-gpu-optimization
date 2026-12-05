"""Compare bit-identical SpMM plans and end-to-end tuning with a reference planner."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
from time import perf_counter
import tracemalloc

import numpy as np
import torch

from torch_gpu_optimization._historical import historical_builtins

from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import make_spmm_tiles
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm import sparse_spmm_tune as tune_module
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_tilespmm_compare_bench import inputs_like_tilespmm


def reference_planner(path):
    spec = importlib.util.spec_from_file_location("spmm_original_planner", path)
    module = importlib.util.module_from_spec(spec)
    module.__dict__["__builtins__"] = historical_builtins({
        "linear_splitk": "torch_gpu_optimization.linear.linear_splitk",
        "sparse_spmm": "torch_gpu_optimization.sparse.spmm.sparse_spmm",
        "sparse_spmm_packed": "torch_gpu_optimization.sparse.spmm.sparse_spmm_packed",
    })
    spec.loader.exec_module(module)
    return module.make_spmm_tiles


def assert_same_plan(expected, actual):
    for name, a, b in zip(expected._fields, expected, actual, strict=True):
        torch.testing.assert_close(b, a, atol=0, rtol=0, msg=lambda message: f"{name}: {message}")


def check_plans(old):
    random = np.random.default_rng(19)
    for n in (0, 1, 17, 65, 96):
        for key_limit, base in ((16, 0), (75, 0), (64, 2**31 - 100)):
            column_lists = [random.choice(key_limit, size=random.integers(0, key_limit + 1),
                                          replace=False).astype(np.int32) + base for _ in range(n)]
            degrees = [len(cols) for cols in column_lists]
            offsets = torch.tensor([0, *np.cumsum(degrees, dtype=np.int32)], dtype=torch.int32)
            columns = torch.from_numpy(np.concatenate([np.sort(x) for x in column_lists])
                                       if n else np.empty(0, dtype=np.int32))
            for minimum in (0.03125, 0.125, 0.5):
                for cluster in (False, True):
                    for compact in (False, True):
                        options = dict(minimum=minimum, cluster=cluster, compact=compact)
                        assert_same_plan(old(offsets, columns, **options),
                                         make_spmm_tiles(offsets, columns, **options))
    repeated_offsets = torch.arange(17, dtype=torch.int32) * 16
    for columns in (torch.arange(16, dtype=torch.int32).flip(0).repeat(16),
                    torch.zeros(256, dtype=torch.int32)):
        for fn in (old, make_spmm_tiles):
            try:
                fn(repeated_offsets, columns, cluster=True, compact=True)
            except ValueError as exc:
                assert "sorted distinct" in str(exc)
            else:
                raise AssertionError("Expected malformed tiled columns to be rejected")
    print("180 exact plan cases and malformed-column checks passed", flush=True)


def peak_bytes(run):
    tracemalloc.start()
    try:
        run()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def time_tuning(planner, offsets, columns, values, features):
    original = tune_module.make_spmm_tiles
    tune_module.make_spmm_tiles = planner
    try:
        torch.cuda.synchronize(features.device)
        begin = perf_counter()
        tuned = tune_module.tune_csr_spmm(offsets, columns, values, features)
        torch.cuda.synchronize(features.device)
        return (perf_counter() - begin) * 1000, tuned
    finally:
        tune_module.make_spmm_tiles = original


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=1)
    parser.add_argument("--width", type=int, choices=(32, 64), default=64)
    parser.add_argument("--with-tune", action="store_true")
    parser.add_argument("--profile", choices=("baseline", "vectorized"))
    parser.add_argument("--profile-method", default="hybrid-packed-8")
    args = parser.parse_args()
    if args.profile and not args.with_tune:
        parser.error("GPU profiling requires --with-tune")
    torch.set_num_threads(2)
    old = reference_planner(args.baseline)
    offsets, columns, _, shape = load_matrix(args.matrix)
    planners = {"baseline": old, "vectorized": make_spmm_tiles}
    calls = {name: (lambda fn=fn: fn(offsets, columns, minimum=0.125, cluster=True, compact=True))
             for name, fn in planners.items()}
    expected = calls["baseline"]()
    actual = calls["vectorized"]()
    assert_same_plan(expected, actual)
    windows = actual.bases.numel()
    plan_bytes = sum(t.nbytes for t in actual)
    del expected, actual
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(matrix=args.matrix.name, phase=args.phase, rows=shape[0], columns=shape[1], nnz=columns.numel(),
                windows=windows, plan_bytes=plan_bytes, python_numpy=np.__version__,
                source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                              cwd=Path(__file__).resolve().parent).strip())
    names = tuple(planners)
    with (args.out / "prep.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("planner", "round", "wall_ms"))
        for round_id in range(7):
            for name in (names if (round_id + args.phase) % 2 else names[::-1]):
                begin = perf_counter()
                calls[name]()
                writer.writerow((name, round_id, round((perf_counter() - begin) * 1000, 4)))
    meta["peak_traced_bytes"] = {name: peak_bytes(fn) for name, fn in calls.items()}
    if args.with_tune:
        values, dense = inputs_like_tilespmm(columns.numel(), shape[1], args.width)
        prepared = {}
        meta["gpu"] = torch.cuda.get_device_name()
        meta["width"] = args.width
        for name in names:
            _, prepared[name] = time_tuning(planners[name], offsets, columns, values, dense)
        with (args.out / "tune.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("planner", "round", "wall_ms", "selected"))
            for round_id in range(3):
                for name in (names if (round_id + args.phase) % 2 else names[::-1]):
                    ms, prepared[name] = time_tuning(planners[name], offsets, columns, values, dense)
                    writer.writerow((name, round_id, round(ms, 4), prepared[name].method))
        dense.neg_()
        torch.testing.assert_close(prepared["baseline"](dense), prepared["vectorized"](dense),
                                   atol=0, rtol=0)
        meta["selected"] = {name: method.method for name, method in prepared.items()}
        if args.profile:
            original = tune_module.make_spmm_tiles
            tune_module.make_spmm_tiles = planners[args.profile]
            try:
                candidates = tune_module._spmm_candidates(offsets, columns, values, args.width)
            finally:
                tune_module.make_spmm_tiles = original
            if args.profile_method not in candidates:
                parser.error("the fixed profile method is unavailable for this matrix")
            method = candidates[args.profile_method]
            meta["profile_method"] = args.profile_method
            method(dense)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                retained = method(dense)
            expected = retained.new_empty(retained.shape)
            expected.copy_(prepared["baseline"](dense))
            retained.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(retained, expected, atol=0, rtol=0)
            torch.cuda.profiler.start()
            try:
                for _ in range(32):
                    graph.replay()
                torch.cuda.synchronize()
            finally:
                torch.cuda.profiler.stop()
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    main()
