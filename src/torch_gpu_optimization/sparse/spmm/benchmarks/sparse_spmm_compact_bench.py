"""Compare exact CSR SpMM with int32 and compact column IDs."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
import subprocess

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import sample
from torch_gpu_optimization.sparse.sddmm.sparse_sddmm import compact_columns
from torch_gpu_optimization.sparse.spmm.sparse_spmm import csr_spmm, make_segment_plan
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.spmm.sparse_spmm_tune import _spmm_candidates, tune_csr_spmm
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_tilespmm_compare_bench import inputs_like_tilespmm


@torch.inference_mode()
def check_compact_spmm():
    for limit, dtype in ((255, torch.uint8), (256, torch.uint16), (32768, torch.uint16),
                         (65535, torch.uint16), (65536, torch.int32)):
        tile = torch.arange(limit - 15, limit + 1, dtype=torch.int32)
        rows = [tile] * 16 + [tile[:3], torch.arange(70, dtype=torch.int32), tile[:0]]
        offsets = torch.tensor([0, *torch.tensor([row.numel() for row in rows]).cumsum(0).tolist()],
                               dtype=torch.int32)
        columns = torch.cat(rows)
        encoded = compact_columns(columns, limit + 1)
        assert encoded.dtype == dtype
        torch.testing.assert_close(encoded.int(), columns, atol=0, rtol=0)
        dense = torch.arange((limit + 1) * 19, device="cuda").reshape(-1, 19).remainder(7).half()
        values = dense.new_ones(columns.numel())
        reference = torch.stack([dense[row.long()].float().sum(0) for row in rows])
        methods = _spmm_candidates(offsets, columns, values, 19, encoded_columns=encoded)
        assert "hybrid" in methods
        for run in methods.values():
            torch.testing.assert_close(run(dense), reference, atol=0, rtol=0)
        segments = make_segment_plan(offsets, 8, long_rows_only=True).cuda()
        split = csr_spmm(offsets.cuda(), encoded.cuda(), values.float(), dense.float(),
                         segments=segments, segment_size=8)
        torch.testing.assert_close(split, reference, atol=0, rtol=0)
        tuned = tune_csr_spmm(offsets, columns, values, dense, rounds=1, replays=4,
                              products_per_graph=2, compact_indices=True)
        assert tuned.column_dtype == dtype
        out = torch.empty_like(reference)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            tuned(dense, out=out)
        values.mul_(2)
        dense.neg_()
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, -2 * reference, atol=0, rtol=0)
    print("Compact SpMM: uint8, uint16, int32 fallback, unsigned boundaries and changed-input replay passed")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=1)
    parser.add_argument("--width", type=int, choices=(32, 64, 128), default=64)
    parser.add_argument("--method", choices=("csr-w1", "packed-4", "packed-16", "hybrid",
                                             "hybrid-packed-4", "hybrid-packed-8"), required=True)
    parser.add_argument("--profile", choices=("int32", "compact"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    offsets, columns, _, shape = load_matrix(args.matrix)
    encoded = compact_columns(columns, shape[1])
    if encoded.dtype == columns.dtype:
        parser.error("this matrix does not narrow its column dtype")
    values, dense = inputs_like_tilespmm(columns.numel(), shape[1], args.width)
    runs = {name: _spmm_candidates(offsets, columns, values, args.width, encoded_columns=indices)[args.method]
            for name, indices in (("int32", columns), ("compact", encoded))}
    with torch.sparse.check_sparse_tensor_invariants():
        cpu_csr = torch.sparse_csr_tensor(offsets, columns, values.cpu().double(), size=shape)
    expected = (cpu_csr @ dense.cpu().double()).cuda().float()
    output = torch.empty_like(expected)
    graphs = {}
    for name, run in runs.items():
        fn = partial(run, dense, out=output)
        output.fill_(float("nan"))
        torch.testing.assert_close(fn(), expected, atol=0, rtol=0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fn()
        graphs[name] = graph
    dense.neg_()
    for graph in graphs.values():
        output.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(output, -expected, atol=0, rtol=0)
    meta = dict(matrix=args.matrix.name, phase=args.phase, width=args.width, rows=shape[0], columns=shape[1],
                nnz=columns.numel(), maximum_column=columns.max().item(), encoding=str(encoded.dtype),
                int32_bytes=columns.nbytes, compact_bytes=encoded.nbytes,
                method=args.method, profile=args.profile, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), source=subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], text=True, cwd=Path(__file__).resolve().parent).strip())
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for _ in range(32):
                graphs[args.profile].replay()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    names = tuple(graphs)
    with (args.out / "latency.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("encoding", "round", "graph_us"))
        for round_id in range(9):
            order = names if (round_id + args.phase) % 2 else names[::-1]
            for name in order:
                graphs[name].replay()
                usec = sample(graphs[name].replay, "graph-gpu", 50, *events)
                writer.writerow((name, round_id, round(usec, 4)))


if __name__ == "__main__":
    main()
