"""Compare fresh and cached hybrid plans through a synchronized eager batch."""

import argparse
import csv
import json
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter

import torch

from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan, sampled_csr_attention_hybrid
from torch_gpu_optimization.sparse.attention.sparse_attention_plan_cache import cached_attention_window_plan
from torch_gpu_optimization.sparse.attention.sparse_row_softmax import make_row_buckets, sampled_csr_attention
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--profile-preparation", choices=("fresh", "cached", "cached-packed"))
    parser.add_argument("--compare-auto-warps", action="store_true",
                        help="Compare fixed and automatic warps with QK width 33 and value width 67")
    parser.add_argument("--compare-plan-residency", action="store_true",
                        help="Compare packed uploads and GPU-resident plans at QK width 33 and value width 67")
    parser.add_argument("--calls", nargs="+", type=int, default=(64, 256, 512, 2048))
    args = parser.parse_args()
    if any(calls < 1 for calls in args.calls):
        parser.error("--calls requires positive batch sizes")
    torch.set_num_threads(2)
    torch.manual_seed(551 + args.phase)
    offsets, columns, _, shape = load_matrix(args.matrix)
    tuned = args.compare_auto_warps or args.compare_plan_residency
    width, value_width = (33, 67) if tuned else (64, 64)
    q, k, v = (torch.randn((n, d), device="cuda", dtype=torch.bfloat16)
               for n, d in ((shape[0], width), (shape[1], width), (shape[1], value_width)))
    options = dict(key_tile=128, compact_keys=True, adaptive_keys=tuned)
    args.out.mkdir(parents=True, exist_ok=True)

    def host_cache(directory):
        return cached_attention_window_plan(offsets, columns, shape, cache_dir=directory, **options)

    # An empty, unique directory measures a miss without disturbing persistent hits.
    with tempfile.TemporaryDirectory() as directory:
        t0 = perf_counter()
        initial = host_cache(directory)
        miss = (perf_counter() - t0) * 1e6
    cached = host_cache(args.cache_dir)
    assert cached.tile_groups == initial.tile_groups
    for actual, expected in zip(cached._tensors(), initial._tensors(), strict=True):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def packed(online=False):
        buckets = make_row_buckets(offsets).to("cuda")
        empty = torch.nonzero(offsets.diff() == 0).flatten().int().cuda()
        off, cols = offsets.cuda(), columns.cuda()
        launch = dict(online_edges=32, block_qk=16, short_qk_tile=32) if online else {}

        def run():
            return sampled_csr_attention(q, k, v, off, cols, buckets, empty_rows=empty,
                                         num_warps=4, rows_per_cta=4, pack_degree=32, block_v=64, **launch)
        return run

    def hybrid(plan, warps, *, packed_upload=False):
        gpu_plan = plan.to("cuda", packed=packed_upload, non_blocking=True)
        launch = dict(remainder_schedule="online", short_qk_tile=32) if tuned else {}

        def run():
            return sampled_csr_attention_hybrid(q, k, v, gpu_plan, single_launch=True,
                                                remainder_warps=warps, **launch)
        return run

    def fresh(warps=4):
        return hybrid(make_attention_window_plan(offsets, columns, shape, **options), warps)

    def reused(warps=4, *, packed_upload=False):
        return hybrid(host_cache(args.cache_dir), warps, packed_upload=packed_upload)

    def reused_packed():
        return reused("auto", packed_upload=True)

    methods = (("packed", packed), ("fresh", fresh), ("cached", reused))
    if args.compare_auto_warps:
        methods = (("packed", packed), ("packed-online", lambda: packed(True)),
                   ("fresh-2", lambda: fresh(2)), ("fresh-auto", lambda: fresh("auto")),
                   ("cached-2", lambda: reused(2)), ("cached-4", reused), ("cached-auto", lambda: reused("auto")))
    resident_setup = {}
    if args.compare_plan_residency:
        def prepare_resident(name, prepare):
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            start = perf_counter()
            run = prepare()
            torch.cuda.synchronize()
            resident_setup[name] = dict(setup_us=(perf_counter() - start) * 1e6,
                                        allocated_bytes=torch.cuda.memory_allocated() - before)
            return run

        resident_whole = prepare_resident("resident-packed", packed)
        resident_online = prepare_resident("resident-packed-online", lambda: packed(True))
        resident_auto = prepare_resident("resident-auto", reused_packed)
        methods = (("packed", packed), ("packed-online", lambda: packed(True)),
                   ("cached-auto", lambda: reused("auto")), ("cached-auto-packed", reused_packed),
                   ("resident-packed", lambda: resident_whole),
                   ("resident-packed-online", lambda: resident_online), ("resident-auto", lambda: resident_auto))
    expected = packed()()
    for _, prepare in methods[1:]:
        torch.testing.assert_close(prepare()(), expected, atol=4e-5, rtol=2e-5)
    del expected
    meta = dict(matrix=args.matrix.name, rows=shape[0], columns=shape[1], edges=columns.numel(),
                phase=args.phase, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                profile=args.profile_preparation, commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                cache_miss_us=miss, plan_bytes=cached.nbytes, selected_edges=cached.covered_edges)
    if tuned:
        meta.update(qk_width=width, value_width=value_width, remainder_schedule="online", short_qk_tile=32)
    if resident_setup:
        meta["resident_setup"] = resident_setup
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    if args.profile_preparation:
        prepare = {"fresh": fresh, "cached": reused, "cached-packed": reused_packed}[args.profile_preparation]
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for _ in range(12):
                run = prepare()
                torch.cuda.synchronize()
                del run
        finally:
            torch.cuda.profiler.stop()
        return
    with (args.out / "latency.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("phase", "calls", "method", "setup_us", "batch_us", "total_us"))
        for index, calls in enumerate(args.calls):
            pivot = (args.phase + index) % len(methods)
            for name, prepare in methods[pivot:] + methods[:pivot]:
                torch.cuda.synchronize()
                start = perf_counter()
                run = prepare()
                torch.cuda.synchronize()
                prepared = perf_counter()
                for _ in range(calls):
                    run()
                torch.cuda.synchronize()
                done = perf_counter()
                writer.writerow((args.phase, calls, name, *((x * 1e6) for x in
                                (prepared - start, done - prepared, done - start))))
                del run


if __name__ == "__main__":
    main()
