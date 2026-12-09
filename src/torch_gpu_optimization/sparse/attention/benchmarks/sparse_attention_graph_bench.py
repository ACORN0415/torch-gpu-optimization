"""Time CSR attention on graph files against optional prior implementations.

Every implementation runs in this process on the same mask and feature
values. A round visits the implementations in a shuffled order and times a
batch of eager calls between two synchronizations, so the figure includes each
implementation's host cost. Project routes are also timed as a CUDA Graph
replay. Outputs are compared with an FP64 reference before timing.

Graph files are .npz archives with src_li, dst_li and num_nodes. Fused3S and
turbo-gnn are imported only when their routes are requested. Results go to a
new YYYYMMDD_HHMM directory under --out-root.
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
from statistics import median, quantiles
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import (
    make_row_buckets, sampled_csr_attention, sampled_csr_attention_banded,
)

REPO_ROUTES = {
    "repo-default": {},
    "repo-pack4": dict(rows_per_cta=4, pack_degree=32),
    "repo-online": dict(rows_per_cta=4, pack_degree=32, online_edges=32, block_qk=16, fill=True),
    "repo-online-w2": dict(rows_per_cta=4, pack_degree=32, online_edges=32, block_qk=16, fill=True, num_warps=2),
}
BANDED_ROUTES = {
    "repo-banded": {},
    "repo-banded-nofill": dict(fill=False),
    "repo-banded-packed-kv": dict(packed=1),
}
HYBRID_ROUTES = {
    "repo-hybrid": {},
    "repo-hybrid-keys128": dict(minimum=128, key_tile=128, adaptive_keys=True),
    "repo-hybrid-keys128-min64": dict(minimum=64, key_tile=128, adaptive_keys=True),
}
OTHER_ROUTES = (*BANDED_ROUTES, *HYBRID_ROUTES, "turbo-fp16", "turbo-fp32", "f3s")


def load_graph(path):
    """Return sorted, duplicate-free int32 CSR for rows src and columns dst."""
    data = np.load(path)
    count = int(data["num_nodes"])
    keys = np.unique(data["src_li"].astype(np.int64) * count + data["dst_li"].astype(np.int64))
    rows, cols = keys // count, (keys % count).astype(np.int32)
    offsets = np.zeros(count + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows, minlength=count), out=offsets[1:])
    return torch.from_numpy(offsets.astype(np.int32)), torch.from_numpy(cols), count


def make_features(count, width, seed):
    """Multiples of 1/64 in [-1, 1], exact in FP16 and BF16."""
    generator = torch.Generator().manual_seed(seed)
    return [torch.randint(-64, 65, (count, width), generator=generator).float() / 64 for _ in range(3)]


def reference(q, k, v, offsets, cols, chunk=1 << 20):
    q, k, v = (t.to("cuda", torch.float64) for t in (q, k, v))
    count = q.shape[0]
    rows = torch.arange(count, device="cuda").repeat_interleave(offsets.diff().cuda().long())
    cols = cols.cuda().long()
    logits = torch.empty(cols.numel(), dtype=torch.float64, device="cuda")
    for start in range(0, cols.numel(), chunk):
        part = slice(start, start + chunk)
        logits[part] = (q[rows[part]] * k[cols[part]]).sum(1)
    logits *= q.shape[1] ** -0.5
    maxima = torch.full((count,), -torch.inf, dtype=torch.float64, device="cuda")
    maxima.scatter_reduce_(0, rows, logits, "amax")
    weights = torch.exp(logits - maxima[rows])
    weights /= torch.zeros(count, dtype=torch.float64, device="cuda").index_add_(0, rows, weights)[rows]
    out = torch.zeros((count, v.shape[1]), dtype=torch.float64, device="cuda")
    for start in range(0, cols.numel(), chunk):
        part = slice(start, start + chunk)
        out.index_add_(0, rows[part], weights[part, None] * v[cols[part]])
    return out


def build_route(name, q, k, v, offsets, cols, args):
    """Return (callable, graph-capturable, note)."""
    count, width = q.shape
    if name in REPO_ROUTES:
        options = dict(REPO_ROUTES[name])
        plan = make_row_buckets(offsets, long_chunk=args.long_chunk).to("cuda")
        device_offsets, device_cols = offsets.cuda(), cols.cuda()
        qd, kd, vd = (t.to("cuda", torch.bfloat16) for t in (q, k, v))
        out = torch.empty((count, v.shape[1]), device="cuda")
        if options.pop("fill", False):
            options["empty_rows"] = torch.nonzero(device_offsets.diff() == 0, as_tuple=True)[0].int()
        return (lambda: sampled_csr_attention(qd, kd, vd, device_offsets, device_cols, plan, out=out, **options),
                True, f"bands={len(plan.bands)} long_rows={plan.long_count}")
    if name in BANDED_ROUTES or name.startswith("repo-banded:"):
        # repo-banded:key=value,... overrides the degree classes, for example whole_degree=32.
        options = dict(BANDED_ROUTES.get(name, {}))
        if ":" in name:
            options.update((key, int(value)) for key, value in
                           (item.split("=") for item in name.split(":", 1)[1].split(",")))
        plan = make_row_buckets(offsets.cuda(), long_chunk=options.pop("long_chunk", args.long_chunk))
        device_offsets, device_cols = offsets.cuda(), cols.cuda()
        qd, kd, vd = (t.to("cuda", torch.bfloat16) for t in (q, k, v))
        if options.pop("packed", 0):
            # Key and value rows of one node share a buffer row, so a neighbour costs one gather stream.
            packed = torch.cat((kd, vd), dim=1)
            kd, vd = packed[:, :width], packed[:, width:]
        out = torch.empty((count, v.shape[1]), device="cuda")
        if not options.pop("fill", True):
            plan = plan._replace(empty_rows=None)
        return (lambda: sampled_csr_attention_banded(qd, kd, vd, device_offsets, device_cols, plan, out=out,
                                                     **options),
                True, f"bands={len(plan.bands)} long_rows={plan.long_count}")
    if name in HYBRID_ROUTES:
        plan = make_attention_window_plan(offsets.cuda(), cols.cuda(), (count, count), **HYBRID_ROUTES[name])
        qd, kd, vd = (t.to("cuda", torch.bfloat16) for t in (q, k, v))
        out = torch.empty((count, v.shape[1]), device="cuda")
        return (lambda: sampled_csr_attention_hybrid(qd, kd, vd, plan, single_launch=True,
                                                     remainder_schedule="online", out=out),
                True, f"windows={plan.starts.numel()} window_edges={plan.covered_edges}")
    if name.startswith("turbo"):
        from turbo_gnn import AdjacencyForwardBackwardWithNodeBuckets, graph_transformer_aggr
        import scipy.sparse as sp
        csr = sp.csr_matrix((np.ones(cols.numel(), np.float32), cols.numpy(), offsets.numpy()), shape=(count, count))
        csc = csr.tocsc()
        csc.sort_indices()
        wide = lambda array: torch.from_numpy(array.astype(np.int64))  # noqa: E731
        graph = AdjacencyForwardBackwardWithNodeBuckets.from_csr(
            wide(csr.indptr), wide(csr.indices), wide(csc.indptr), wide(csc.indices)).to("cuda")
        dtype = torch.float16 if name.endswith("16") else torch.float32
        # turbo-gnn scores Q[neighbour] . K[centre], so the roles of q and k swap.
        tq, tk, tv = (t.to("cuda", dtype)[:, None, :].contiguous() for t in (k, q, v))
        scale = float(width ** -0.5)

        def run():
            with torch.no_grad():
                return graph_transformer_aggr(graph, tq[:, 0], Q=tq, K=tk, V=tv, scale=scale)[:, 0]
        return run, False, "CSR, per-node buckets"
    if name == "f3s":
        sys.path.insert(0, str(args.f3s_path))
        import F3S
        zeros = lambda size: torch.zeros(size, dtype=torch.int, device="cuda")  # noqa: E731
        prepared = F3S.preprocess_gpu(cols.cuda(), offsets.cuda(), count, 16, 16,
                                      zeros((count + 15) // 16), zeros(cols.numel()), zeros(cols.numel()))
        row_offsets, sorted_rows, _, _, _, columns, bitmap, _ = prepared
        qh, kh, vh = (t.to("cuda", torch.float16).contiguous() for t in (q, k, v))
        # Fused3S divides the logits by its scaling argument.
        scale = float(width ** 0.5)

        def run():
            result = F3S.f3s_1tb1rw_scheduled_permuteV(row_offsets, sorted_rows, columns, bitmap, count,
                                                       qh, kh, vh, scale, 8)
            return [t for t in result if t.ndim == 2][0][:count]
        return run, False, "FP16 Tensor Core, 16x8 blocks"
    raise ValueError(f"Unknown route {name}")


def wall_us(run, calls):
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(calls):
        run()
    torch.cuda.synchronize()
    return (perf_counter() - start) * 1e6 / calls


def replay_us(graph, calls):
    first, last = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(calls):
        graph.replay()
    last.record()
    last.synchronize()
    return first.elapsed_time(last) * 1000 / calls


def summary(samples):
    low, _, high = quantiles(samples, n=4)
    return dict(median_us=round(median(samples), 3), q1_us=round(low, 3), q3_us=round(high, 3))


def time_preprocessing(offsets, cols, count, repeats):
    """Median host or device seconds for the planners; old loops come from the check module."""
    from torch_gpu_optimization.sparse.attention.checks.sparse_attention_long_rows_check import (
        loop_row_buckets, loop_window_plan)

    def timed(run, sync=False, repeat=repeats):
        samples = []
        for _ in range(repeat):
            if sync:
                torch.cuda.synchronize()
            start = perf_counter()
            run()
            if sync:
                torch.cuda.synchronize()
            samples.append((perf_counter() - start) * 1e3)
        return round(median(samples), 3)

    device_offsets, device_cols = offsets.cuda(), cols.cuda()
    shape = (count, count)
    make_attention_window_plan(device_offsets, device_cols, shape)
    record = dict(
        window_plan_host_ms=timed(lambda: make_attention_window_plan(offsets, cols, shape)),
        window_plan_cuda_ms=timed(lambda: make_attention_window_plan(device_offsets, device_cols, shape), True),
        window_plan_host_upload_ms=timed(lambda: make_attention_window_plan(offsets, cols, shape).to("cuda"), True),
        row_buckets_host_ms=timed(lambda: make_row_buckets(offsets)),
        row_buckets_cuda_ms=timed(lambda: make_row_buckets(device_offsets), True),
    )
    if offsets.diff().max().item() <= 1024:
        record["row_buckets_loop_ms"] = timed(lambda: loop_row_buckets(offsets))
        record["window_plan_loop_ms"] = timed(lambda: (loop_window_plan(offsets, cols, shape),
                                                       loop_row_buckets(offsets)), repeat=min(repeats, 3))
    for minimum, key_tile in ((128, 32), (128, 128), (64, 128), (16, 128)):
        plan = make_attention_window_plan(device_offsets, device_cols, shape, minimum=minimum, key_tile=key_tile,
                                          adaptive_keys=True)
        record[f"windows_min{minimum}_keys{key_tile}"] = plan.starts.numel()
        record[f"window_edges_min{minimum}_keys{key_tile}"] = plan.covered_edges
    return record


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs", type=Path, nargs="+", required=True)
    parser.add_argument("--widths", type=int, nargs="+", default=(64,))
    parser.add_argument("--routes", nargs="+", default=("repo-default", "repo-pack4", "repo-online", "repo-hybrid"),
                        help=f"any of {(*REPO_ROUTES, *OTHER_ROUTES)} or repo-banded:key=value,...")
    parser.add_argument("--rounds", type=int, default=15)
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--long-chunk", type=int, default=512)
    parser.add_argument("--tolerance", type=float, default=2e-3, help="relative Frobenius error bound")
    parser.add_argument("--preprocessing", action="store_true", help="time the planners instead of the kernels")
    parser.add_argument("--f3s-path", type=Path, help="directory holding the built Fused3S extension")
    parser.add_argument("--note", default="")
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    out_dir = args.out_root / datetime.now().strftime("%Y%m%d_%H%M")
    out_dir.mkdir(parents=True, exist_ok=False)
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).parent).stdout.strip()
    config = {key: [str(item) for item in value] if isinstance(value, (list, tuple)) else
              (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}
    config.update(revision=revision, torch=torch.__version__, gpu=torch.cuda.get_device_name(0),
                  argv=sys.argv, affinity=sorted(__import__("os").sched_getaffinity(0)))
    (out_dir / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    rng = random.Random(args.seed)
    records = []
    for path in args.graphs:
        offsets, cols, count = load_graph(path)
        degrees = offsets.diff()
        base = dict(graph=path.stem, rows=count, edges=cols.numel(), max_degree=int(degrees.max()),
                    rows_over_1024=int((degrees > 1024).sum()))
        if args.preprocessing:
            records.append({**base, **time_preprocessing(offsets, cols, count, 5)})
            print(records[-1], flush=True)
            continue
        for width in args.widths:
            q, k, v = make_features(count, width, args.seed)
            expected = reference(q, k, v, offsets, cols)
            routes = {}
            for name in args.routes:
                record = dict(base, width=width, route=name)
                try:
                    run, capturable, note = build_route(name, q, k, v, offsets, cols, args)
                    output = run()
                    error = ((output.double() - expected).norm() / expected.norm()).item()
                    row_error = (output.double() - expected).abs().amax(1)
                    record.update(note=note, rel_fro=error, rows_over_2e_2=int((row_error > 2e-2).sum()),
                                  agrees=bool(error <= args.tolerance))
                    for _ in range(3):
                        run()
                    graph = None
                    if capturable:
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            run()
                    routes[name] = (run, graph, record, [], [])
                except Exception as error:  # a failing route is a result, not a reason to stop
                    record.update(note=f"{type(error).__name__}: {str(error)[:160]}", agrees=False)
                    records.append(record)
                    print(record, flush=True)
            del expected
            order = list(routes)
            for _ in range(args.rounds):
                rng.shuffle(order)
                for name in order:
                    run, graph, _, wall, replay = routes[name]
                    wall.append(wall_us(run, args.calls))
                    if graph is not None:
                        replay.append(replay_us(graph, args.calls))
            for name in args.routes:
                if name not in routes:
                    continue
                _, _, record, wall, replay = routes[name]
                record.update({"wall_" + key: value for key, value in summary(wall).items()})
                if replay:
                    record.update({"graph_" + key: value for key, value in summary(replay).items()})
                record["wall_samples_us"] = " ".join(f"{sample:.2f}" for sample in wall)
                records.append(record)
                print({key: value for key, value in record.items() if key != "wall_samples_us"}, flush=True)
            routes.clear()
            torch.cuda.empty_cache()
    fields = list(dict.fromkeys(key for record in records for key in record))
    name = "preprocessing.csv" if args.preprocessing else "timings.csv"
    with (out_dir / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print("results:", out_dir)


if __name__ == "__main__":
    main()
