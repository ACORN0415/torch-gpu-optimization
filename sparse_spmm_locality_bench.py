"""Compare CSR SpMM row schedules on clustered and independent column indices."""

import argparse
import csv
import gzip
import hashlib
import tarfile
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


def load_matrix(path):
    import numpy as np
    from scipy import sparse
    from scipy.io import mmread

    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, "r:gz") as archive:
            expected = path.name.removesuffix(".tar.gz") + ".mtx"
            members = [item for item in archive if item.isfile() and Path(item.name).name == expected]
            if len(members) != 1:
                raise ValueError(f"Expected exactly one {expected} in the matrix archive")
            matrix = sparse.csr_matrix(mmread(archive.extractfile(members[0])))
    else:
        with gzip.open(path, "rt") as stream:
            edges = np.loadtxt(stream, dtype=np.int64, ndmin=2)
        if not edges.size or edges.shape[1] != 2 or edges.min() < 0 or edges.max() >= np.iinfo(np.int32).max:
            raise ValueError("Expected a nonempty two-column SNAP edge list with nonnegative int32 IDs")
        size = int(edges.max()) + 1
        matrix = sparse.csr_matrix(
            (np.ones(len(edges), dtype=np.float32), (edges[:, 0], edges[:, 1])),
            shape=(size, size),
        )
    if np.iscomplexobj(matrix.data):
        raise ValueError("Complex Matrix Market inputs are unsupported")
    if max(*matrix.shape, matrix.nnz) > np.iinfo(np.int32).max:
        raise ValueError("Matrix dimensions and nonzero count must fit in int32")
    matrix.sum_duplicates()
    matrix.sort_indices()
    return (torch.from_numpy(matrix.indptr).int(), torch.from_numpy(matrix.indices).int(),
            torch.from_numpy(matrix.data).float(), matrix.shape)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=("natural", "identity", "anchor", "compact", "selective", "fused", "natural-wide", "fused-wide"))
    parser.add_argument("--matrix", type=Path, help="SuiteSparse Matrix Market archive or gzipped SNAP edge list")
    parser.add_argument("--compact", action="store_true", help="Benchmark the active-row plan on a public matrix")
    parser.add_argument("--empty-sweep", action="store_true",
                        help="Vary the number of empty rows in a fixed-size synthetic matrix")
    parser.add_argument("--empty-percent", type=int, choices=(0, 25, 50, 75, 90), default=75,
                        help="Empty-row percentage for a synthetic profile")
    parser.add_argument("--empty-layout", choices=("random", "tail", "compare"), default="random",
                        help="Distribute empty rows randomly, place them at the tail, or compare both")
    parser.add_argument("--wide-tiles", action="store_true", help="Include 128-column active-row tiles")
    args = parser.parse_args()
    if args.profile in ("natural-wide", "fused-wide"):
        args.wide_tiles = True
    if args.wide_tiles:
        args.compact = True
    if args.empty_layout != "random" and not args.empty_sweep:
        parser.error("--empty-layout requires --empty-sweep")
    if args.profile and args.empty_layout == "compare":
        parser.error("Select one empty-row layout for profiling")
    if args.matrix and args.empty_sweep:
        parser.error("Choose a public matrix or the synthetic sweep")
    if args.empty_sweep:
        args.compact = True
    if (args.compact or args.profile in ("compact", "selective", "fused")) and not (args.matrix or args.empty_sweep):
        parser.error("The compact path requires --matrix or --empty-sweep")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(924 + args.phase)
    torch.backends.cuda.matmul.allow_tf32 = False
    metadata = dict(torch=str(torch.__version__), triton=triton.__version__,
                    device=torch.cuda.get_device_name(), phase=args.phase,
                    commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    if args.matrix:
        with args.matrix.open("rb") as source:
            digest = hashlib.sha256()
            for chunk in iter(lambda: source.read(1 << 20), b""):
                digest.update(chunk)
            metadata["matrix_sha256"] = digest.hexdigest()
        metadata["matrix"] = args.matrix.name
        offsets_cpu, cols_cpu, values_cpu, (rows, columns) = load_matrix(args.matrix)
        degrees = offsets_cpu.diff()
        metadata.update(nnz=len(cols_cpu), empty_rows=int((degrees == 0).sum()),
                        max_degree=int(degrees.max()))
    metadata["empty_sweep"] = args.empty_sweep
    if args.empty_sweep:
        metadata["empty_layout"] = args.empty_layout
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    cases = ((32768, 32768, 128, True),) if args.profile else (
        (8192, 8192, 64, True), (32768, 32768, 128, True),
        (8192, 8192, 64, False), (32768, 32768, 128, False))
    if args.matrix:
        cases = [(rows, columns, width, False) for width in ((128,) if args.profile else (64, 128))]
    if args.empty_sweep:
        widths = (128,) if args.profile else (64, 128)
        fractions = (args.empty_percent,) if args.profile else (0, 25, 50, 75, 90)
        layouts = ("random", "tail") if args.empty_layout == "compare" else (args.empty_layout,)
        if args.empty_layout == "compare":
            if args.phase % 2:
                layouts = layouts[::-1]
            fractions = (25, 50, 75)
        cases = [(65536, 32768, width, (percent, layout))
                 for width in widths for percent in fractions for layout in layouts]
    with (args.out / "latency.csv").open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("rows", "columns", "width", "pattern", "method", "clock", "repeat", "us",
                         "metadata_bytes", "prepare_us", "nnz", "empty_rows"))
        for rows, columns, width, clustered in cases:
            if args.matrix:
                offsets, cols, values = offsets_cpu.cuda(), cols_cpu.cuda(), values_cpu.cuda()
                pattern = args.matrix.name
            elif args.empty_sweep:
                percent, layout = clustered
                empty_count = rows * percent // 100
                degrees = torch.full((rows,), 16, dtype=torch.int32)
                if layout == "random":
                    rng = torch.Generator().manual_seed(120 + args.phase)
                    degrees[torch.randperm(rows, generator=rng)[:empty_count]] = 0
                else:
                    degrees[rows - empty_count:] = 0
                offsets_cpu = torch.cat((degrees.new_zeros(1), degrees.cumsum(0, dtype=torch.int32)))
                indices = make_input(rows, columns, False, 120 + args.phase)
                # Keep the active rows' values and columns in the same order
                # so only their output row positions differ across layouts.
                active_count = rows - empty_count
                cols_cpu = indices[:active_count].flatten()
                value_rng = torch.Generator().manual_seed(215 + args.phase)
                values = (torch.rand((active_count, indices.shape[1]), generator=value_rng).flatten() - 0.5).cuda()
                offsets, cols = offsets_cpu.cuda(), cols_cpu.cuda()
                pattern = f"empty-{percent}" if layout == "random" else f"tail-{percent}"
            else:
                indices = make_input(rows, columns, clustered, 120 + args.phase)
                offsets = torch.arange(rows + 1, device="cuda", dtype=torch.int32) * 16
                cols = indices.flatten().cuda()
                values = torch.rand(cols.numel(), device="cuda") - 0.5
                pattern = "clustered" if clustered else "independent"
            torch.cuda.synchronize()
            begin = perf_counter()
            if args.matrix or args.empty_sweep:
                nonempty = degrees > 0
                anchor = torch.full((rows,), columns, dtype=torch.int32)
                anchor[nonempty] = cols_cpu[offsets_cpu[:-1][nonempty].long()]
            else:
                anchor = indices[:, 0]
            order = torch.argsort(anchor, stable=True).int().cuda()
            torch.cuda.synchronize()
            prep = (perf_counter() - begin) * 1e6
            if args.empty_sweep:
                rhs_rng = torch.Generator(device="cuda").manual_seed(349 + args.phase)
                dense = torch.randn((columns, width), device="cuda", generator=rhs_rng)
            else:
                dense = torch.randn((columns, width), device="cuda")
            csr = torch.sparse_csr_tensor(offsets, cols, values, (rows, columns), check_invariants=True)
            identity = torch.arange(rows, device="cuda", dtype=torch.int32)

            def run(row_order=None, active_rows=None, empty_rows=None, fuse_empty=False, block_n=64):
                return csr_spmm(offsets, cols, values, dense, block_k=16, num_warps=2, block_n=block_n,
                                row_order=row_order, active_rows=active_rows, empty_rows=empty_rows, fuse_empty=fuse_empty)

            methods = {"torch-csr": lambda: torch.sparse.mm(csr, dense), "natural": run,
                       "identity": lambda: run(identity), "anchor": lambda: run(order)}
            plan_stats = {"identity": (rows * 4, 0), "anchor": (rows * 4, prep)}
            if args.compact or args.profile in ("compact", "selective", "fused"):
                torch.cuda.synchronize()
                begin = perf_counter()
                active = torch.nonzero(degrees, as_tuple=True)[0].int().cuda()
                torch.cuda.synchronize()
                compact_prep = (perf_counter() - begin) * 1e6
                methods["compact"] = lambda: run(active_rows=active)
                plan_stats["compact"] = (active.numel() * active.element_size(), compact_prep)
                begin = perf_counter()
                empty = torch.nonzero(degrees == 0, as_tuple=True)[0].int().cuda()
                torch.cuda.synchronize()
                selective_prep = compact_prep + (perf_counter() - begin) * 1e6
                methods["selective"] = lambda: run(active_rows=active, empty_rows=empty)
                methods["fused"] = lambda: run(active_rows=active, empty_rows=empty, fuse_empty=True)
                plan_stats["selective"] = ((active.numel() + empty.numel()) * 4, selective_prep)
                plan_stats["fused"] = plan_stats["selective"]
                if args.wide_tiles:
                    methods["natural-wide"] = lambda: run(block_n=128)
                    methods["fused-wide"] = lambda: run(active_rows=active, empty_rows=empty,
                                                        fuse_empty=True, block_n=128)
                    plan_stats["fused-wide"] = plan_stats["fused"]
                for method in ("compact", "selective", "fused", "natural-wide", "fused-wide"):
                    if method not in methods:
                        continue
                    torch.testing.assert_close(methods[method](), run(), atol=0, rtol=0)
            reference = methods["torch-csr"]()
            for callback in methods.values():
                torch.testing.assert_close(callback(), reference, atol=2e-5, rtol=2e-5)
            torch.testing.assert_close(run(order), run(), atol=0, rtol=0)
            empty_rows_count = int((degrees == 0).sum()) if args.matrix or args.empty_sweep else 0
            if args.profile:
                metadata.update(profile=args.profile, rows=rows, columns=columns, width=width,
                                empty_rows=empty_rows_count)
                (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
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
                for repeat in range(2 * len(names)):
                    offset = (repeat + args.phase) % len(names)
                    for name in names[offset:] + names[:offset]:
                        callback = graphs[name].replay if clock == "graph-gpu" else methods[name]
                        elapsed = sample(callback, clock, 12, start, end)
                        writer.writerow((rows, columns, width, pattern,
                                         name, clock, repeat + 1, round(elapsed, 4),
                                         *plan_stats.get(name, (0, 0)), cols.numel(), empty_rows_count))
            file.flush()
            print(rows, width, clustered, "passed", flush=True)


if __name__ == "__main__":
    main()
