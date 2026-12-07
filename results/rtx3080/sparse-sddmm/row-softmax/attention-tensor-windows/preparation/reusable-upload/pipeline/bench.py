"""Compare serial and overlapped CSR plan uploads with two reusable CUDA buffers."""

import argparse
import csv
from itertools import cycle, islice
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


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrices", type=Path, nargs=2, required=True)
    parser.add_argument("--phase", type=int, default=1)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("--out", type=Path)
    output.add_argument("--profile", choices=("serial", "overlap"))
    output.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    compute = torch.cuda.current_stream()
    copy_stream = torch.cuda.Stream()
    snapshots, features, buffers, references = [], [], [], []
    options = dict(single_launch=True, remainder_schedule="online", short_qk_tile=32, remainder_warps="auto")
    for matrix in args.matrices:
        offsets, columns, _, shape = load_matrix(matrix)
        plan = make_attention_window_plan(offsets, columns, shape, key_tile=128,
                                          adaptive_keys=True, compact_keys=True)
        packed = plan.prepare_upload(pin_memory=True)
        device_plan = plan.to("cuda")
        qkv = feed(device_plan, 33, 67, args.phase, False)
        snapshots.append(packed)
        features.append(qkv)
        buffers.append(torch.empty_like(packed.storage, device="cuda"))
        references.append(sampled_csr_attention_hybrid(*qkv, device_plan, **options))
    # Retain both buffers until both streams have finished. Cross-stream events
    # protect the producer's next write and the consumer's next read.
    ready = [torch.cuda.Event() for _ in snapshots]
    consumed = [torch.cuda.Event() for _ in snapshots]
    copy_stream.wait_stream(compute)

    def calculate(index, plan):
        return sampled_csr_attention_hybrid(*features[index], plan, **options)

    def upload(index):
        return snapshots[index].to("cuda", out=buffers[index], non_blocking=True)

    def run(count, *, overlap, verify=False):
        used = set()
        results = []
        for index in islice(cycle(range(len(snapshots))), count):
            if overlap:
                with torch.cuda.stream(copy_stream):
                    if index in used:
                        copy_stream.wait_event(consumed[index])
                    plan = upload(index)
                    copy_stream.record_event(ready[index])
                compute.wait_event(ready[index])
            else:
                plan = upload(index)
            result = calculate(index, plan)
            if overlap:
                compute.record_event(consumed[index])
                used.add(index)
            if verify:
                results.append((result, index))
        if verify:
            torch.cuda.synchronize()
            for result, index in results:
                torch.testing.assert_close(result, references[index], atol=0, rtol=0)
        return result

    wrong_storage = torch.empty(snapshots[0].storage.numel() + 1, dtype=torch.uint8, device="cuda")
    for bad in (wrong_storage, wrong_storage[1:]):
        try:
            snapshots[0].to("cuda", out=bad)
        except ValueError:
            continue
        raise AssertionError("Accepted a wrong-sized or misaligned upload buffer")
    assert upload(0).starts.data_ptr() == buffers[0].data_ptr()
    for overlap in (False, True):
        run(6, overlap=overlap, verify=True)
    for index, (q, _, _) in enumerate(features):
        q.neg_()
        references[index] = calculate(index, snapshots[index].to("cuda"))
    for overlap in (False, True):
        run(6, overlap=overlap, verify=True)
    torch.cuda.synchronize()

    if args.check_only:
        print("Bitwise checks passed across alternate uploads before and after changing Q.")
        return

    if args.profile:
        torch.cuda.profiler.start()
        try:
            run(64, overlap=args.profile == "overlap")
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return

    rng = random.Random(args.phase)
    with args.out.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("phase", "calls", "method", "median_batch_us", "peak_extra_bytes", "upload_buffer_bytes"))
        buffer_bytes = sum(buffer.nbytes for buffer in buffers)
        for count in (2, 16, 64):
            timings = {False: [], True: []}
            peaks = {False: [], True: []}
            for _ in range(9):
                for overlap in rng.sample([False, True], 2):
                    torch.cuda.synchronize()
                    prior = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = perf_counter()
                    run(count, overlap=overlap)
                    torch.cuda.synchronize()
                    timings[overlap].append((perf_counter() - start) * 1e6)
                    peaks[overlap].append(torch.cuda.max_memory_allocated() - prior)
            for overlap in timings:
                writer.writerow((args.phase, count, "overlap" if overlap else "serial",
                                 round(median(timings[overlap]), 3), max(peaks[overlap]), buffer_bytes))


if __name__ == "__main__":
    main()
