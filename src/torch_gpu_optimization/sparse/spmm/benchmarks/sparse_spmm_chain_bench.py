"""Benchmark BF16 inter-layer activation stores in a two-layer CSR pipeline."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import group_empty_spmm_rows, hybrid_spmm, make_spmm_tiles
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


@torch.inference_mode()
def main():
    names = ("direct-bf16", "cast-bf16", "pitched-bf16", "torch-fp32")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--phase", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--final-bf16", action="store_true")
    parser.add_argument("--profile", choices=(*names, "final-cast-bf16"))
    args = parser.parse_args()
    final_bf16 = args.final_bf16 or args.profile == "final-cast-bf16"
    final_dtype = torch.bfloat16 if final_bf16 else torch.float32
    if final_bf16:
        names = (*names, "final-cast-bf16")
    torch.set_num_threads(2)
    torch.manual_seed(2341 + args.phase)
    offsets, cols, _, shape = load_matrix(args.matrix)
    if shape[0] != shape[1] or not shape[0] or args.width < 1:
        parser.error("Expected a square matrix and a positive feature width")
    plan = group_empty_spmm_rows(
        offsets, make_spmm_tiles(offsets, cols, minimum=.125, cluster=True, compact=True),
    ).to("cuda")
    degree = offsets.diff()
    scale = degree.float().clamp_min(1).rsqrt().repeat_interleave(degree).cuda()
    offsets, cols = offsets.cuda(), cols.cuda()
    v1, v2 = [(torch.randn(cols.numel(), device="cuda") * scale).bfloat16() for _ in range(2)]
    x = torch.randn(shape[1], args.width, dtype=torch.bfloat16, device="cuda")
    x32 = x.float()
    bias1, bias2 = [torch.randn(args.width, device="cuda") * .125 for _ in range(2)]
    a1, a2 = [torch.sparse_csr_tensor(offsets, cols, v.float(), size=shape) for v in (v1, v2)]

    def layer(values, features, bias, *, dtype=torch.float32, alignment=1):
        return hybrid_spmm(offsets, cols, values, features, plan, num_warps=4, small_tail=True,
                           bias=bias, relu=True, output_dtype=dtype, output_alignment=alignment)

    def direct(alignment):
        hidden = layer(v1, x, bias1, dtype=torch.bfloat16, alignment=alignment)
        return layer(v2, hidden, bias2, dtype=final_dtype)

    def separate_cast(*, direct_hidden=False):
        hidden = (layer(v1, x, bias1, dtype=torch.bfloat16) if direct_hidden
                  else layer(v1, x, bias1).to(torch.bfloat16))
        return layer(v2, hidden, bias2).to(final_dtype)

    def fp32_reference():
        hidden = torch.relu(a1 @ x32 + bias1)
        return torch.relu(a2 @ hidden + bias2)

    methods = {
        "direct-bf16": lambda: direct(1),
        "cast-bf16": separate_cast,
        "pitched-bf16": lambda: direct(16),
        "torch-fp32": lambda: fp32_reference().to(final_dtype),
    }
    if final_bf16:
        methods["final-cast-bf16"] = lambda: separate_cast(direct_hidden=True)
    # Round at the same activation boundary for the correctness reference.
    expected = torch.relu(a2 @ torch.relu(a1 @ x32 + bias1).bfloat16().float() + bias2)
    expected = expected.to(final_dtype)
    full = fp32_reference()
    hidden_cast = layer(v1, x, bias1).to(torch.bfloat16)
    hidden_direct = layer(v1, x, bias1, dtype=torch.bfloat16)
    hidden_bit_differences = (
        hidden_cast.view(torch.int16) != hidden_direct.view(torch.int16)
    ).sum().item()
    del hidden_cast, hidden_direct
    parity = {}
    peak = {}
    baseline = separate_cast()
    for name, method in methods.items():
        actual = method()
        if name != "torch-fp32":
            torch.testing.assert_close(actual, expected, atol=.01, rtol=.01)
        delta = actual.float() - full
        parity[name] = {
            "max_abs_vs_rounded_torch": (actual.float() - expected.float()).abs().max().item(),
            "max_abs_vs_fp32_chain": delta.abs().max().item(),
            "rmse_vs_fp32_chain": delta.square().mean().sqrt().item(),
            "unequal_vs_separate_cast": (actual != baseline).sum().item(),
            "bit_differences_vs_separate_cast": (
                (actual.view(torch.int16) != baseline.view(torch.int16)).sum().item()
                if final_bf16 else None
            ),
        }
        del actual, delta
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        actual = method()
        torch.cuda.synchronize()
        peak[name] = torch.cuda.max_memory_allocated() - before
        del actual

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "environment.json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "phase": args.phase,
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "shape": shape, "nnz": cols.numel(), "matrix": args.matrix.name, "width": args.width,
        "peak_tensor_bytes": peak, "parity": parity, "profile": args.profile,
        "hidden_bit_differences_vs_separate_cast": hidden_bit_differences,
        "output_dtype": str(final_dtype),
        "pitched_stride": ((args.width + 15) // 16) * 16,
    }, indent=2) + "\n")
    if args.profile:
        graph = capture(methods[args.profile])
        torch.cuda.profiler.start()
        try:
            for _ in range(32):
                graph.replay()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return
    graphs = {name: capture(method) for name, method in methods.items()}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "clock", "repeat", "us"))
        for clock in ("graph-gpu", "eager-wall"):
            for repeat in range(12):
                pivot = (args.phase + repeat) % len(names)
                for name in names[pivot:] + names[:pivot]:
                    run = graphs[name].replay if clock == "graph-gpu" else methods[name]
                    writer.writerow((name, clock, repeat + 1, round(sample(run, clock, 12, start, end), 4)))


if __name__ == "__main__":
    main()
