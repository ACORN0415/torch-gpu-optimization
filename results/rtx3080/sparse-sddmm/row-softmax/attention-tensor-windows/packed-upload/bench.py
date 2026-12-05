"""Measure aligned packed and separate uploads of a hybrid attention plan."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan, sampled_csr_attention_hybrid
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


def storage_bytes(plan):
    buffers = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in plan._tensors()}
    return sum(buffers.values())


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", required=True, type=int)
    parser.add_argument("--profile", choices=("separate", "packed", "queued"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(4300 + args.phase)
    offsets, cols, _, shape = load_matrix(args.matrix)
    device = torch.device("cuda")
    single = args.matrix.name == "bcsstk17.tar.gz"

    def build():
        return make_attention_window_plan(offsets, cols, shape, key_tile=128, compact_keys=True)

    def move(cpu_plan, method):
        return cpu_plan.to(device, packed=method == "packed", non_blocking=method == "queued")

    plan = build()
    names = ("separate", "packed", "queued")
    device_plans = {name: move(plan, name) for name in names}
    with torch.device(device):
        assert storage_bytes(move(plan, "packed")) == storage_bytes(device_plans["packed"])
    torch.cuda.synchronize()
    for gpu_plan in device_plans.values():
        for actual, expected in zip(gpu_plan._tensors(), plan._tensors(), strict=True):
            torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)
    for cpu_tensor, packed_tensor in zip(plan._tensors(), device_plans["packed"]._tensors(), strict=True):
        torch.testing.assert_close(packed_tensor.cpu(), cpu_tensor, atol=0, rtol=0)
        assert packed_tensor.is_contiguous()
        if packed_tensor.numel():
            assert packed_tensor.data_ptr() % 128 == 0
    assert len({tensor.untyped_storage().data_ptr() for tensor in device_plans["packed"]._tensors()}) == 1

    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(matrix=args.matrix.name, phase=args.phase, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                logical_bytes=plan.nbytes, storage_bytes={name: storage_bytes(gpu_plan)
                                                          for name, gpu_plan in device_plans.items()},
                windows=plan.starts.numel(), covered_edges=plan.covered_edges, edges=cols.numel(),
                key_dtype=str(plan.columns.dtype), profile=args.profile)
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for _ in range(32):
                move(plan, args.profile)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return
    q, k, v = (torch.randn((count, 64), dtype=torch.bfloat16, device=device)
               for count in (shape[0], shape[1], shape[1]))

    def render(gpu_plan):
        return sampled_csr_attention_hybrid(q, k, v, gpu_plan, single_launch=single, remainder_warps=4 if single else 2)

    expected = render(device_plans["separate"])
    for name in ("packed", "queued"):
        torch.testing.assert_close(render(device_plans[name]), expected, atol=0, rtol=0)
    del expected
    graphs = {name: capture(lambda gpu_plan=gpu_plan: render(gpu_plan)) for name, gpu_plan in device_plans.items()}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "metric", "trial", "us"))
        for repeat in range(24):
            pivot = (args.phase + repeat) % len(names)
            order = names[pivot:] + names[:pivot]
            for name in order:
                torch.cuda.synchronize()
                before = perf_counter()
                uploaded = move(plan, name)
                torch.cuda.synchronize()
                writer.writerow((name, "upload", repeat, (perf_counter() - before) * 1e6))
                del uploaded
                writer.writerow((name, "graph", repeat, sample(graphs[name].replay, "graph-gpu", 12, start, end)))
        for repeat in range(6):
            pivot = (args.phase + repeat) % len(names)
            order = names[pivot:] + names[:pivot]
            for name in order:
                torch.cuda.synchronize()
                before = perf_counter()
                uploaded = move(build(), name)
                torch.cuda.synchronize()
                writer.writerow((name, "prepare", repeat, (perf_counter() - before) * 1e6))
                del uploaded


if __name__ == "__main__":
    main()
