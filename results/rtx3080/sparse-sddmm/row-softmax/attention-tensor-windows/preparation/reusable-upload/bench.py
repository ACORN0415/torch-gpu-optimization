"""Benchmark repeated uploads of one CPU CSR attention plan."""

import argparse
import csv
from pathlib import Path
import random
from statistics import median
from time import perf_counter

import torch

from torch_gpu_optimization.sparse.attention.benchmarks.sparse_attention_long_row_bench import feed
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import (
    make_attention_window_plan, sampled_csr_attention_hybrid,
)
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.weights.benchmarks.sparse_weight_residual_tune import capture


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=1)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", type=Path)
    output.add_argument("--profile", choices=("separate", "repack", "prepared", "pinned"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    offsets, columns, _, shape = load_matrix(args.matrix)
    plan = make_attention_window_plan(offsets, columns, shape, key_tile=128,
                                      adaptive_keys=True, compact_keys=True)
    rng = random.Random(args.phase)
    torch.cuda.current_stream()
    prep = {False: [], True: []}
    for _ in range(7):
        for pin in rng.sample([False, True], 2):
            start = perf_counter()
            packed = plan.prepare_upload(pin_memory=pin)
            prep[pin].append((perf_counter() - start) * 1e6)
            del packed
    prepared = plan.prepare_upload()
    pinned = plan.prepare_upload(pin_memory=True)
    assert not prepared.storage.is_pinned() and pinned.storage.is_pinned()

    def upload(method):
        if method == "prepared":
            return prepared.to("cuda", non_blocking=True)
        if method == "pinned":
            return pinned.to("cuda", non_blocking=True)
        return plan.to("cuda", packed=method == "repack", non_blocking=True)

    methods = ("separate", "repack", "prepared", "pinned")
    expected = upload("separate")
    q, k, v = feed(expected, 33, 67, args.phase, False)
    options = dict(single_launch=True, remainder_schedule="online", short_qk_tile=32, remainder_warps="auto")

    def check_plan(device_plan):
        assert device_plan.tile_groups == expected.tile_groups
        assert device_plan.buckets.bands == expected.buckets.bands
        for target, original in zip(device_plan._tensors(), expected._tensors(), strict=True):
            assert torch.equal(target, original)
            assert target.dtype == original.dtype and target.shape == original.shape

    actual = {method: upload(method) for method in methods[1:]}
    for device_plan in actual.values():
        check_plan(device_plan)
        torch.testing.assert_close(sampled_csr_attention_hybrid(q, k, v, device_plan, **options),
                                   sampled_csr_attention_hybrid(q, k, v, expected, **options), atol=0, rtol=0)
    other_stream = torch.cuda.Stream()
    with torch.cuda.stream(other_stream):
        independent = upload("pinned")
    torch.cuda.current_stream().wait_stream(other_stream)
    check_plan(independent)
    assert independent.offsets.data_ptr() != actual["pinned"].offsets.data_ptr()
    graph, graph_out = capture(lambda: sampled_csr_attention_hybrid(q, k, v, independent, **options))
    q.neg_()
    graph_out.fill_(float("nan"))
    graph.replay()
    torch.testing.assert_close(graph_out, sampled_csr_attention_hybrid(q, k, v, expected, **options), atol=0, rtol=0)

    def copies(method, count):
        for _ in range(count):
            device_plan = upload(method)
            torch.cuda.synchronize()
            del device_plan

    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            copies(args.profile, 12)
        finally:
            torch.cuda.profiler.stop()
        return
    timings = {method: [] for method in methods}
    for _ in range(9):
        for method in rng.sample(methods, len(methods)):
            start = perf_counter()
            copies(method, 16)
            timings[method].append((perf_counter() - start) * 1e6 / 16)
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("matrix", "phase", "method", "plan_bytes", "packed_bytes", "prepare_us", "upload_us"))
        for method in methods:
            prep_us = median(prep[method == "pinned"]) if method in ("prepared", "pinned") else 0
            writer.writerow((args.matrix.name, args.phase, method, plan.nbytes, pinned.storage.nbytes,
                             round(prep_us, 3), round(median(timings[method]), 3)))


if __name__ == "__main__":
    main()
