"""Measure one-time CSR SpMM tuning and replay on fresh feature tensors."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import sample
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm_tune import _spmm_candidates, tune_csr_spmm
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_tilespmm_compare_bench import inputs_like_tilespmm


@torch.inference_mode()
def check_tuned_spmm():
    degrees = [16] * 16 + [0, 3, 5, 1, 50, 0]
    offsets = torch.tensor([0, *torch.tensor(degrees).cumsum(0).tolist()], dtype=torch.int32)
    columns = torch.cat([torch.arange(n, dtype=torch.int32) for n in degrees])
    shape = (len(degrees), 64)
    for dtype in (torch.float16, torch.bfloat16):
        values = torch.ones(columns.numel(), device="cuda", dtype=dtype)
        features = torch.arange(64 * 44, device="cuda").reshape(64, 44).remainder(7).to(dtype)
        sample_input = features[:, :37]
        tuned = tune_csr_spmm(offsets, columns, values, sample_input, rounds=2, replays=6, products_per_graph=4)
        dense = torch.empty_like(features)
        dense.copy_(features)
        dense = dense[:, :37]
        out = torch.empty(len(degrees), 37, device="cuda")
        with torch.sparse.check_sparse_tensor_invariants():
            csr = torch.sparse_csr_tensor(offsets, columns, values.cpu().float(), size=shape)
        ref = csr @ dense.cpu().float()
        assert tuned(dense, out=out) is out
        torch.testing.assert_close(out.cpu(), ref, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tuned(dense, out=out)
        values.mul_(2)
        dense.neg_()
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out.cpu(), -2 * ref, atol=0, rtol=0)
        try:
            tuned(dense.contiguous())
        except ValueError:
            pass
        else:
            raise AssertionError("Expected different feature pitch to be rejected")
        try:
            tuned(dense, out=torch.empty_like(out, requires_grad=True))
        except ValueError:
            pass
        else:
            raise AssertionError("Expected grad-tracked output to be rejected")
        try:
            tune_csr_spmm(offsets, columns + 64, values, sample_input)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected out-of-range columns to be rejected")
        try:
            tune_csr_spmm(offsets, columns, values, sample_input, products_per_graph=0)
        except ValueError:
            pass
        else:
            raise AssertionError("Expected a zero-sized graph batch to be rejected")
        empty = tune_csr_spmm(torch.zeros(1, dtype=torch.int32), columns[:0], values[:0], sample_input)
        assert empty(dense).shape == (0, 37)
        unordered_offsets = torch.tensor([0, 3, 3, 5], dtype=torch.int32)
        unordered_cols = torch.tensor([6, 0, 6, 8, 7], dtype=torch.int32)
        unordered_values = torch.ones(5, dtype=dtype, device="cuda")
        unordered = tune_csr_spmm(unordered_offsets, unordered_cols, unordered_values, sample_input,
                                  rounds=1, replays=2)
        assert all(not name.startswith("hybrid") for name, _ in unordered.timings_us)
        ref = torch.stack((2 * dense[6].float() + dense[0].float(), torch.zeros_like(dense[0]).float(),
                           dense[8].float() + dense[7].float()))
        torch.testing.assert_close(unordered(dense), ref, atol=0, rtol=0)
        wide = _spmm_candidates(offsets, columns, values, 64 * 65535 + 1)
        assert wide and all(not name.startswith("hybrid") for name in wide)
    print("Tuned SpMM: FP16/BF16, pitched inputs, output validation, unordered CSR, changing values and graph replay passed")


def timed_tune(offsets, columns, values, dense):
    torch.cuda.synchronize(dense.device)
    before = torch.cuda.memory_allocated(dense.device)
    torch.cuda.reset_peak_memory_stats(dense.device)
    start = perf_counter()
    tuned = tune_csr_spmm(offsets, columns, values, dense)
    torch.cuda.synchronize(dense.device)
    return tuned, dict(wall_ms=(perf_counter() - start) * 1000,
                       peak_bytes=torch.cuda.max_memory_allocated(dense.device) - before,
                       retained_bytes=torch.cuda.memory_allocated(dense.device) - before,
                       selected=tuned.method, candidates_us=dict(tuned.timings_us))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--width", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--phase", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    offsets, columns, _, shape = load_matrix(args.matrix)
    values, dense = inputs_like_tilespmm(columns.numel(), shape[1], args.width)
    tuned, cold = timed_tune(offsets, columns, values, dense)
    del tuned
    tuned, warm = timed_tune(offsets, columns, values, dense)

    # Tuning uses the original sample. Verify the selected method and controls
    # on a different address and with changed features before timing.
    test_dense = dense.flip(1).neg_()
    methods = _spmm_candidates(offsets, columns, values, args.width)
    methods["selected"] = tuned
    with torch.sparse.check_sparse_tensor_invariants():
        cpu_csr = torch.sparse_csr_tensor(offsets, columns, values.cpu().double(), size=shape)
    expected = (cpu_csr @ test_dense.cpu().double()).cuda().float()
    output = torch.empty_like(expected)
    graphs = {}
    for name, method in methods.items():
        if args.profile and name != "selected":
            continue
        fn = partial(method, test_dense, out=output)
        output.fill_(float("nan"))
        torch.testing.assert_close(fn(), expected, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        graphs[name] = graph

    env = dict(matrix=args.matrix.name, phase=args.phase, width=args.width, rows=shape[0], columns=shape[1],
               nnz=columns.numel(), triton_output_bytes=output.nbytes,
               source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                              cwd=Path(__file__).resolve().parent).strip(),
               gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), cold=cold, warm=warm)
    (args.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")

    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for _ in range(32):
                graphs["selected"].replay()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return

    names = tuple(graphs)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "round", "us"))
        for round_id in range(9):
            pivot = (round_id + args.phase) % len(names)
            for name in names[pivot:] + names[:pivot]:
                graphs[name].replay()
                writer.writerow((name, round_id, round(sample(graphs[name].replay, "graph-gpu", 50, start, end), 4)))


if __name__ == "__main__":
    main()
