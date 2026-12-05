"""Compare row-window Tensor Core SpMM to CUDA-core CSR and PyTorch CSR."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.sparse.spmm.sparse_spmm import csr_spmm
from torch_gpu_optimization.sparse.spmm.sparse_spmm_hybrid import group_empty_spmm_rows, hybrid_spmm, make_spmm_tiles, prepare_spmm_weights
from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", type=int, default=1)
    parser.add_argument("--width", type=int, default=64)
    split_configs = {"split-2-1": (2, 1), "split-2-2": (2, 2), "split-4-1": (4, 1), "split-4-2": (4, 2)}
    fill_configs = {"fill-2": (2, None), "fill-4": (4, None), "fill-split-4-1": (4, 1)}
    fill_controls = ("fill-csr-half", "fill-csr-fp32")
    channel_configs = {f"fill-w{warps}-n{tile}": (warps, tile)
                       for warps in (2, 4) for tile in (16, 32, 128)}
    pitch_configs = {
        f"pitch{pitch}-w{warps}-n{tile}": (pitch, warps, tile)
        for pitch in (16, 32) for warps, tile in ((4, 32), (2, 64), (2, 128))
    }
    tail_configs = {f"tail-w{warps}-n{tile}": (warps, tile)
                    for warps, tile in ((4, 32), (2, 64), (4, 64), (2, 128))}
    output_modes = ("out16-w4-n64", "out32-w4-n64", "out16-w2-n128", "out32-w2-n128",
                    "out16-copy-w4-n64", "out16-sum-w4-n64", "contiguous-sum-w4-n64")
    epilogue_modes = ("epilogue-fused", "epilogue-eager", "epilogue-inplace", "epilogue-compiled")
    cast_modes = ("bf16-fused", "bf16-cast", "bf16-compiled")
    parser.add_argument("--cast-sweep", action="store_true")
    parser.add_argument("--epilogue-sweep", action="store_true")
    parser.add_argument("--output-pitch-sweep", action="store_true")
    parser.add_argument("--tail-sweep", action="store_true")
    parser.add_argument("--pitch-sweep", action="store_true")
    parser.add_argument("--channel-sweep", action="store_true")
    parser.add_argument("--fill-sweep", action="store_true")
    parser.add_argument("--split-sweep", action="store_true")
    parser.add_argument("--graph-profile", action="store_true")
    parser.add_argument("--profile", choices=("hybrid", "cluster", "cluster-low", "cluster-compact", "cluster-prepared", "cluster-prepared-w2", "cluster-compact-w2", "csr-half", "csr4", "csr2", "torch-csr", *split_configs, *fill_configs, *fill_controls, *channel_configs, *pitch_configs, "pitch16-copy-w4-n32", *tail_configs, *output_modes, *epilogue_modes, *cast_modes))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(451 + args.phase)
    torch.set_num_threads(2)
    if args.matrix:
        offsets, columns, _, (rows, cols) = load_matrix(args.matrix)
    else:
        rows = cols = 8192
        # Three quarters of windows have 32 shared neighbors. The remaining
        # windows use dispersed columns so both backends execute.
        row = torch.arange(rows, dtype=torch.int32)
        group = row // 16
        col = torch.arange(32, dtype=torch.int32)
        column_base = (group % 480)[:, None] * 16
        shared = column_base + col
        dispersed = column_base + (row % 16)[:, None] * 32 + col
        columns = torch.where((group % 4 != 0)[:, None], shared, dispersed).flatten()
        offsets = torch.arange(rows + 1, dtype=torch.int32) * 32
    values = torch.randn(columns.numel(), device="cuda", dtype=torch.float16)
    dense = torch.randn((cols, args.width), device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    started = perf_counter()
    plan = make_spmm_tiles(offsets, columns).to("cuda")
    torch.cuda.synchronize()
    prepare_us = (perf_counter() - started) * 1e6
    plans = {}
    plan_us = {}
    for name, minimum, compact in (
        ("cluster", 0.25, False), ("cluster-low", 0.125, False), ("cluster-compact", 0.125, True),
    ):
        started = perf_counter()
        cpu_plan = make_spmm_tiles(offsets, columns, minimum=minimum, cluster=True, compact=compact)
        plans[name] = cpu_plan.to("cuda")
        torch.cuda.synchronize()
        plan_us[name] = (perf_counter() - started) * 1e6
    if args.matrix is None:
        assert plan.bases.numel() and plan.residual.numel()
    pitch_sweep = args.pitch_sweep or args.profile in (*pitch_configs, "pitch16-copy-w4-n32")
    output_sweep = args.output_pitch_sweep or args.profile in output_modes
    cast_sweep = args.cast_sweep or args.profile in cast_modes
    epilogue_sweep = cast_sweep or args.epilogue_sweep or args.profile in epilogue_modes
    tail_sweep = epilogue_sweep or output_sweep or args.tail_sweep or args.profile in tail_configs
    channel_sweep = tail_sweep or pitch_sweep or args.channel_sweep or args.profile in channel_configs
    fill_plan = None
    fill_prepare_us = None
    if channel_sweep or args.fill_sweep or args.profile in (*fill_configs, *fill_controls):
        started = perf_counter()
        fill_plan = group_empty_spmm_rows(offsets, cpu_plan).to("cuda")
        torch.cuda.synchronize()
        fill_prepare_us = (perf_counter() - started) * 1e6
        degrees = offsets.diff()
        active = torch.nonzero(degrees, as_tuple=True)[0].int().cuda()
        empty = torch.nonzero(degrees == 0, as_tuple=True)[0].int().cuda()
    offsets, columns = offsets.cuda(), columns.cuda()
    compact_plan = plans["cluster-compact"]
    prepare = lambda: prepare_spmm_weights(offsets, values, compact_plan)
    prepared_plan = prepare()
    torch.cuda.synchronize()
    start_pack, end_pack = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start_pack.record()
    for _ in range(12):
        prepare()
    end_pack.record()
    end_pack.synchronize()
    pack_us = start_pack.elapsed_time(end_pack) * 1000 / 12
    values32, dense32 = values.float(), dense.float()
    matrix = torch.sparse_csr_tensor(offsets, columns, values32, size=(rows, cols))
    csr_plan = plan._replace(bases=plan.bases[:0], neighbors=plan.neighbors[:0],
                             mapping=plan.mapping[:0], residual=torch.arange(rows, device="cuda", dtype=torch.int32))
    methods = {
        "hybrid": lambda: hybrid_spmm(offsets, columns, values, dense, plan),
        **{name: (lambda candidate=candidate: hybrid_spmm(offsets, columns, values, dense, candidate))
           for name, candidate in plans.items()},
        "cluster-prepared": lambda: hybrid_spmm(offsets, columns, values, dense, prepared_plan),
        "cluster-prepared-w2": lambda: hybrid_spmm(offsets, columns, values, dense, prepared_plan, num_warps=2),
        "cluster-compact-w2": lambda: hybrid_spmm(offsets, columns, values, dense, compact_plan, num_warps=2),
        "csr-half": lambda: hybrid_spmm(offsets, columns, values, dense, csr_plan),
        "csr4": lambda: csr_spmm(offsets, columns, values32, dense32),
        "csr2": lambda: csr_spmm(offsets, columns, values32, dense32, num_warps=2),
        "torch-csr": lambda: matrix @ dense32,
    }
    if args.split_sweep or fill_plan is not None or args.profile in split_configs:
        for name, (tc, csr) in split_configs.items():
            methods[name] = lambda tc=tc, csr=csr: hybrid_spmm(
                offsets, columns, values, dense, compact_plan, num_warps=tc, residual_warps=csr,
            )
    if fill_plan is not None:
        fill_csr = csr_plan._replace(residual=active, empty_rows=empty)
        methods["fill-csr-half"] = lambda: hybrid_spmm(offsets, columns, values, dense, fill_csr, num_warps=2)
        methods["fill-csr-fp32"] = lambda: csr_spmm(
            offsets, columns, values32, dense32, active_rows=active, empty_rows=empty,
            fuse_empty=True, num_warps=2,
        )
        for name, (tc, csr) in fill_configs.items():
            methods[name] = lambda tc=tc, csr=csr: hybrid_spmm(
                offsets, columns, values, dense, fill_plan, num_warps=tc, residual_warps=csr,
            )
    if channel_sweep:
        for name, (warps, tile) in channel_configs.items():
            methods[name] = lambda warps=warps, tile=tile: hybrid_spmm(
                offsets, columns, values, dense, fill_plan, num_warps=warps, block_n=tile,
            )
    if tail_sweep:
        for name, (warps, tile) in tail_configs.items():
            methods[name] = lambda warps=warps, tile=tile: hybrid_spmm(
                offsets, columns, values, dense, fill_plan, num_warps=warps, block_n=tile, small_tail=True,
            )
    pitched = {}
    copy_us = {}
    if pitch_sweep:
        def make_pitched(alignment):
            rounded = (args.width + alignment - 1) // alignment * alignment
            view = dense.new_empty((cols, rounded))[:, :args.width]
            view.copy_(dense)
            return view

        for alignment in (16, 32):
            pitched[alignment] = make_pitched(alignment)
            start_copy, end_copy = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            torch.cuda.synchronize()
            start_copy.record()
            for _ in range(12):
                make_pitched(alignment)
            end_copy.record()
            end_copy.synchronize()
            copy_us[alignment] = start_copy.elapsed_time(end_copy) * 1000 / 12
        for name, (pitch, warps, tile) in pitch_configs.items():
            methods[name] = lambda pitch=pitch, warps=warps, tile=tile: hybrid_spmm(
                offsets, columns, values, pitched[pitch], fill_plan, num_warps=warps, block_n=tile,
            )
        methods["pitch16-copy-w4-n32"] = lambda: hybrid_spmm(
            offsets, columns, values, make_pitched(16), fill_plan, num_warps=4, block_n=32,
        )
    if output_sweep:
        def output_run(alignment, warps=4, tile=64):
            return hybrid_spmm(offsets, columns, values, dense, fill_plan, num_warps=warps,
                               block_n=tile, small_tail=True, output_alignment=alignment)

        for alignment in (16, 32):
            methods[f"out{alignment}-w4-n64"] = lambda alignment=alignment: output_run(alignment)
            methods[f"out{alignment}-w2-n128"] = lambda alignment=alignment: output_run(alignment, 2, 128)
        methods["out16-copy-w4-n64"] = lambda: output_run(16).contiguous()
        methods["out16-sum-w4-n64"] = lambda: output_run(16).sum(dim=1)
        methods["contiguous-sum-w4-n64"] = lambda: output_run(1).sum(dim=1)
    epilogue_peak = {}
    if epilogue_sweep:
        bias = torch.randn(args.width, dtype=torch.float32, device="cuda")

        def pointwise(product, shift):
            return torch.relu(product + shift)

        compiled = torch.compile(pointwise, fullgraph=True)
        multiply = methods["tail-w4-n64"]
        methods["epilogue-fused"] = lambda: hybrid_spmm(
            offsets, columns, values, dense, fill_plan, num_warps=4, block_n=64,
            small_tail=True, bias=bias, relu=True,
        )
        methods["epilogue-eager"] = lambda: (multiply() + bias).relu_()
        methods["epilogue-inplace"] = lambda: multiply().add_(bias).relu_()
        methods["epilogue-compiled"] = lambda: compiled(multiply(), bias)
    if cast_sweep:
        def pointwise_bf16(product, shift):
            return torch.relu(product + shift).to(torch.bfloat16)

        compiled_bf16 = torch.compile(pointwise_bf16, fullgraph=True)
        methods["bf16-fused"] = lambda: hybrid_spmm(
            offsets, columns, values, dense, fill_plan, num_warps=4, block_n=64,
            small_tail=True, bias=bias, relu=True, output_dtype=torch.bfloat16,
        )
        methods["bf16-cast"] = lambda: methods["epilogue-fused"]().to(torch.bfloat16)
        methods["bf16-compiled"] = lambda: compiled_bf16(multiply(), bias)
    expected = methods["torch-csr"]()
    epilogue_reference = torch.relu(expected + bias) if epilogue_sweep else None
    rounded_mismatches = {}
    max_error = {}
    for name, method in methods.items():
        actual = method()
        reference = epilogue_reference if name in epilogue_modes else (
            expected.sum(dim=1) if "-sum-" in name else expected
        )
        if name in cast_modes:
            reference = epilogue_reference.to(torch.bfloat16)
            rounded_mismatches[name] = (actual != reference).sum().item()
            torch.testing.assert_close(actual, reference, atol=1e-4, rtol=8e-3)
        else:
            torch.testing.assert_close(actual, reference, atol=2e-4 if "-sum-" in name else 1e-4, rtol=2e-5)
        max_error[name] = (actual - reference).abs().max().item()
    del actual
    if epilogue_sweep:
        for name in (*epilogue_modes, *(cast_modes if cast_sweep else ())):
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            actual = methods[name]()
            torch.cuda.synchronize()
            epilogue_peak[name] = torch.cuda.max_memory_allocated() - before
            del actual
    (args.out / "environment.json").write_text(json.dumps({
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "shape": [rows, cols], "width": args.width, "nnz": columns.numel(), "phase": args.phase,
        "tc_windows": plan.bases.numel(), "residual_rows": plan.residual.numel(),
        "tc_edges": (plan.mapping >= 0).sum().item(), "max_error": max_error,
        "plan_bytes": sum(t.numel() * t.element_size() for t in plan), "prepare_us": prepare_us,
        "cluster_plans": {
            name: {"windows": candidate.bases.numel(), "edges": (candidate.mapping >= 0).sum().item(),
                   "bytes": sum(t.numel() * t.element_size() for t in candidate), "prepare_us": plan_us[name]}
            for name, candidate in plans.items()
        },
        "prepared_weights": {
            "plan_bytes": sum(t.numel() * t.element_size() for t in prepared_plan),
            "weight_bytes": prepared_plan.mapping.numel() * prepared_plan.mapping.element_size(),
            "warm_prepare_us": pack_us,
        },
        "empty_fill_plan": {
            "empty_rows": fill_plan.empty_rows.numel(), "active_residual_rows": fill_plan.residual.numel(),
            "bytes": sum(t.numel() * t.element_size() for t in fill_plan), "prepare_us": fill_prepare_us,
        } if fill_plan is not None else None,
        "dense_pitch": {
            alignment: {"stride": tensor.stride(0), "bytes": tensor.untyped_storage().nbytes(),
                        "copy_batch_us_per_call": copy_us[alignment]}
            for alignment, tensor in pitched.items()
        },
        "bf16_mismatches_vs_rounded_reference": rounded_mismatches,
        "epilogue_peak_tensor_bytes": epilogue_peak,
        "output_storage": {
            alignment: {"stride": (args.width + alignment - 1) // alignment * alignment,
                        "bytes": rows * ((args.width + alignment - 1) // alignment * alignment) * 4}
            for alignment in (1, 16, 32)
        } if output_sweep else {},
        "profile": args.profile, "graph_profile": args.graph_profile,
    }, indent=2) + "\n")
    if args.profile:
        callback = methods[args.profile]
        graph = capture(callback) if args.graph_profile else None
        run = graph.replay if graph is not None else callback
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            for _ in range(32):
                run()
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        return
    graphs = {name: capture(method) for name, method in methods.items()}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    names = tuple(methods)
    with (args.out / "latency.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("method", "clock", "repeat", "us"))
        for clock in ("graph-gpu", "eager-wall"):
            for repeat in range(2 * len(names)):
                pivot = (args.phase + repeat) % len(names)
                for name in names[pivot:] + names[:pivot]:
                    run = graphs[name].replay if clock == "graph-gpu" else methods[name]
                    writer.writerow((name, clock, repeat + 1, round(sample(run, clock, 12, start, end), 4)))


if __name__ == "__main__":
    main()
