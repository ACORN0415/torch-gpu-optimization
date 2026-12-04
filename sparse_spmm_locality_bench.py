"""Compare CSR SpMM row schedules on clustered and independent column indices."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter

import torch
import triton

from grouped_gemm_schedule_bench import capture, sample
from sparse_spmm import csr_spmm


def make_input(rows, columns, clustered, seed):
    rng = torch.Generator().manual_seed(seed)
    groups = torch.randperm(rows, generator=rng) % (columns // 64)
    starts = groups[:, None] * 64 if clustered else 0
    limit = 64 if clustered else columns
    # Select distinct indices by giving each row a disjoint band for each sample.
    band = limit // 16
    indices = starts + torch.arange(16) * band + torch.randint(band, (rows, 16), generator=rng)
    return indices.int()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=("natural", "identity", "anchor"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(924 + args.phase)
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = dict(torch=str(torch.__version__), triton=triton.__version__,
                    device=torch.cuda.get_device_name(), phase=args.phase,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    cases = ((32768, 32768, 128, True),) if args.profile else (
        (8192, 8192, 64, True), (32768, 32768, 128, True),
        (8192, 8192, 64, False), (32768, 32768, 128, False))
    with (args.out / "latency.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("rows", "columns", "width", "pattern", "method", "clock", "repeat", "us",
                         "metadata_bytes", "anchor_prepare_us"))
        for rows, columns, width, clustered in cases:
            indices = make_input(rows, columns, clustered, 120 + args.phase)
            torch.cuda.synchronize()
            begin = perf_counter()
            order = torch.argsort(indices[:, 0], stable=True).int().cuda()
            torch.cuda.synchronize()
            prep = (perf_counter() - begin) * 1e6
            offsets = torch.arange(rows + 1, device="cuda", dtype=torch.int32) * 16
            cols = indices.flatten().cuda()
            values = torch.rand(cols.numel(), device="cuda") - 0.5
            dense = torch.randn((columns, width), device="cuda")
            csr = torch.sparse_csr_tensor(offsets, cols, values, (rows, columns), check_invariants=True)
            identity = torch.arange(rows, device="cuda", dtype=torch.int32)

            def run(row_order=None):
                return csr_spmm(offsets, cols, values, dense, block_k=16, num_warps=2, row_order=row_order)

            methods = {"torch-csr": lambda: torch.sparse.mm(csr, dense), "natural": run,
                       "identity": lambda: run(identity), "anchor": lambda: run(order)}
            reference = methods["torch-csr"]()
            for callback in methods.values():
                torch.testing.assert_close(callback(), reference, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(run(order), run(), atol=0, rtol=0)
            if args.profile:
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
                try:
                    for _ in range(32):
                        methods[args.profile]()
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.profiler.stop()
                return
            graphs = {name: capture(callback) for name, callback in methods.items()}
            names = tuple(methods)
            for clock in ("graph-gpu", "eager-wall"):
                for repeat in range(8):
                    offset = (repeat + args.phase) % len(names)
                    for name in names[offset:] + names[:offset]:
                        callback = graphs[name].replay if clock == "graph-gpu" else methods[name]
                        elapsed = sample(callback, clock, 12, start, end)
                        writer.writerow((rows, columns, width, "clustered" if clustered else "independent",
                                         name, clock, repeat + 1, round(elapsed, 4),
                                         rows * 4 if name in ("identity", "anchor") else 0,
                                         round(prep, 2) if name == "anchor" else 0))
            file.flush()
            print(rows, width, clustered, "passed", flush=True)


if __name__ == "__main__":
    main()
