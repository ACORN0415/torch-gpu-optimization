"""Compare two-pass split-K and ordinary linear on small-M CUDA GEMMs."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_splitk import _compact_tail_span, _partial, linear_splitk, linear_streamk, linear_tail_splitk, prepare_linear

SPLITS = (1, 2, 4, 8, 16)
STREAM_METHODS = {"stream1": 1, "stream2": 2}
COMPACT_STREAM_METHODS = {"compact-stream1": 1, "compact-stream2": 2}
DEEP_SPLITS = (32, 64, 128)
TAIL_METHODS = {f"{layout}{s}": s for layout in ("tail", "compact") for s in (2, 4, 8)}
SINGLE_TILES = {
    f"n{n}-d{k}": (n, k) for n, k in ((16, 32), (16, 64), (32, 32), (32, 64), (64, 64))
}
BUFFER_METHODS = ("torch-mm", "torch-out", "triton-out", "triton-bound", "triton-prepared")
SHAPES = ((1, 512, 4096), (4, 1024, 8192), (16, 2048, 4096),
          (16, 4096, 4096), (32, 4096, 4096), (1, 65, 4099))


def inputs(shape, dtype):
    m, n, k = shape
    a = torch.randn((m, k), device="cuda", dtype=dtype) / max(k, 1)**0.5
    return a, torch.randn((n, k), device="cuda", dtype=dtype)


def check_edges():
    for dtype in (torch.float16, torch.bfloat16):
        a, w = inputs((3, 65, 7), dtype)
        run = lambda: linear_splitk(a, w, splits=16)
        out = run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        a.add_(0.125)
        graph.replay()
        torch.testing.assert_close(out, torch.nn.functional.linear(a, w), atol=0.008, rtol=0.008)
        torch.testing.assert_close(linear_splitk(a[:, :0].contiguous(), w[:, :0].contiguous(), splits=4),
                                   torch.zeros_like(out), atol=0, rtol=0)
        assert linear_splitk(a[:0], w, splits=4).shape == (0, 65)
        out = torch.empty_like(out)
        prepared = prepare_linear(a, w, out=out)
        assert prepared() is out
        torch.cuda.synchronize()
        prepared_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(prepared_graph):
            prepared()
        a.mul_(0.5)
        out.fill_(float("nan"))
        prepared_graph.replay()
        torch.testing.assert_close(out, torch.nn.functional.linear(a, w), atol=0.008, rtol=0.008)
        empty = prepare_linear(a[:, :0].contiguous(), w[:, :0].contiguous(), out=out)
        assert empty() is out
        torch.testing.assert_close(out, torch.zeros_like(out), atol=0, rtol=0)


def check_tail_edges():
    cases = (
        (17, 129, 257, 4, {}),
        (35, 129, 257, 5, {}),
        (1, 65, 7, 4, {}),
        (193, 129, 257, 10, {"tile_m": 64, "full_k": True, "group_m": 4, "stages": 3}),
        (129, 129, 193, 5, {"tile_m": 32, "full_k": True, "group_m": 2, "stages": 4}),
        (65, 129, 257, 3, {"tile_m": 32, "full_k": True, "group_m": 4}),
    )
    for dtype in (torch.float16, torch.bfloat16):
        for m, n, k, wave, options in cases:
            a, w = inputs((m, n, k), dtype)
            out = a.new_empty((m, n))
            for compact in (False, True):
                def run():
                    return linear_tail_splitk(a, w, splits=8, wave_size=wave, compact_workspace=compact,
                                              out=out, **options)

                out.fill_(float("nan"))
                assert run() is out
                torch.testing.assert_close(out, (a.double() @ w.double().T).to(dtype), atol=0.008, rtol=0.008)
                graph = capture(run)
                a.mul_(0.5)
                out.fill_(float("nan"))
                graph.replay()
                expected = (a.double() @ w.double().T).to(dtype)
                torch.testing.assert_close(out, expected, atol=0.008, rtol=0.008)
            torch.testing.assert_close(linear_tail_splitk(a[:, :0].contiguous(), w[:, :0].contiguous(), out=out),
                                       torch.zeros_like(out), atol=0, rtol=0)
            assert linear_tail_splitk(a[:0], w).shape == (0, n)
    print("Tail Split-K padded/compact, grouped prefix, odd axes, and Graph replay passed", flush=True)


def check_stream_edges():
    cases = (
        (1, 15, 257, {"programs": 68}),
        (17, 129, 257, {"programs": 5}),
        (3, 65, 33, {"programs": 1024}),
        (65, 129, 257, {"programs": 5, "tile_m": 64, "full_k": True, "stages": 3,
                        "compact_workspace": True}),
        (65, 129, 257, {"programs": 3, "tile_m": 32, "full_k": True, "stages": 4}),
        (33, 65, 31, {"programs": 3, "tile_m": 64, "full_k": True}),
    )
    for dtype in (torch.float16, torch.bfloat16):
        for m, n, k, options in cases:
            a, w = inputs((m, n, k), dtype)
            output = a.new_empty((m, n))

            def run():
                return linear_streamk(a, w, out=output, **options)

            assert run() is output
            graph = capture(run)
            a.mul_(0.5)
            output.fill_(float("nan"))
            graph.replay()
            expected = (a.double() @ w.double().T).to(dtype)
            torch.testing.assert_close(output, expected, atol=0.008, rtol=0.008)
    a = torch.empty((1, 32800), device="cuda", dtype=torch.float16)
    w = torch.empty((64, 32800), device="cuda", dtype=a.dtype)
    for tile_m, programs in ((16, 1025), (64, 257)):
        try:
            linear_streamk(a, w, tile_m=tile_m, programs=programs)
        except ValueError as error:
            assert "Triton limit" in str(error)
        else:
            raise AssertionError("Unsupported Stream-K reduction should be rejected")
    print("Stream-K boundaries, wide tiles, full-K, grid cap and Graph replay passed", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--profile", choices=("torch", *(f"k{s}" for s in (*SPLITS, *DEEP_SPLITS)), *TAIL_METHODS, *STREAM_METHODS, *COMPACT_STREAM_METHODS, *SINGLE_TILES, *BUFFER_METHODS))
    parser.add_argument("--stream-work", action="store_true")
    parser.add_argument("--stream-deep", action="store_true")
    parser.add_argument("--tail-wave", action="store_true")
    parser.add_argument("--tail-profile-case", type=int, choices=range(7), default=2)
    parser.add_argument("--single-tiles", action="store_true")
    parser.add_argument("--reuse-output", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(501 + args.phase)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    check_edges()
    deep_profiles = (*COMPACT_STREAM_METHODS, *(f"k{s}" for s in DEEP_SPLITS))
    deep = args.stream_deep or args.profile in deep_profiles
    stream_sweep = deep or args.stream_work or args.profile in STREAM_METHODS
    stream_methods = {**STREAM_METHODS, **COMPACT_STREAM_METHODS} if deep else STREAM_METHODS
    split_counts = (*SPLITS, *DEEP_SPLITS) if deep else SPLITS
    tail_sweep = args.tail_wave or args.profile in TAIL_METHODS or stream_sweep
    wave_size = torch.cuda.get_device_properties("cuda").multi_processor_count
    if tail_sweep:
        check_tail_edges()
    if stream_sweep:
        check_stream_edges()
    if tail_sweep and (args.single_tiles or args.reuse_output or args.profile in (*SINGLE_TILES, *BUFFER_METHODS)):
        parser.error("Choose the tail sweep or the tile/output sweep")
    shapes = ((16, 64 * (wave_size // 2), 4096), (16, 64 * wave_size, 4096),
              (16, 64 * wave_size + 1, 4099), (16, 64 * (wave_size + 8), 4096),
              (16, 64 * (wave_size + 24), 4096), (17, 64 * wave_size + 1, 4099),
              (1, 64 * wave_size + 1, 4099)) if tail_sweep else SHAPES
    if deep:
        shapes = ((1, 63, 131075), (1, 191, 65539), (4, 383, 32771), (16, 1536, 16384))
    elif stream_sweep and not args.profile:
        shapes += ((16, 1536, 16384),)
    if args.profile and tail_sweep and args.tail_profile_case >= len(shapes):
        parser.error("The profile case is outside the selected shape list")
    env = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
               phase=args.phase, profile=args.profile, reduced_precision_reduction=False, wave_size=wave_size,
               commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(env, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with ((args.out / "latency.csv").open("w", newline="") as file,
          (args.out / "quality.csv").open("w", newline="") as quality_file):
        quality = csv.writer(quality_file, lineterminator="\n")
        quality.writerow(("m", "n", "k", "dtype", "method", "max_abs", "rms", "mismatches"))
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("m", "n", "k", "dtype", "clock", "method", "repeat", "us", "workspace_bytes"))
        for dtype in ((torch.float16,) if args.profile else (torch.float16, torch.bfloat16)):
            for m, n, k in ((shapes[args.tail_profile_case if tail_sweep else 2],) if args.profile else shapes):
                a, w = inputs((m, n, k), dtype)
                methods = {"torch": lambda: torch.nn.functional.linear(a, w)}
                methods.update({f"k{s}": lambda s=s: linear_splitk(a, w, splits=s) for s in split_counts})
                if tail_sweep:
                    methods.update({
                        name: lambda s=s, compact=name.startswith("compact"): linear_tail_splitk(
                            a, w, splits=s, wave_size=wave_size, compact_workspace=compact,
                        )
                        for name, s in TAIL_METHODS.items()
                    })
                if stream_sweep:
                    methods.update({
                        name: lambda p=p, compact=name.startswith("compact-"): linear_streamk(
                            a, w, programs=p * wave_size, compact_workspace=compact,
                        )
                        for name, p in stream_methods.items()
                    })
                if args.single_tiles or args.reuse_output or args.profile in (*SINGLE_TILES, *BUFFER_METHODS):
                    for name, (tile_n, tile_k) in SINGLE_TILES.items():
                        methods[name] = lambda n=tile_n, k=tile_k: linear_splitk(a, w, tile_n=n, tile_k=k)
                if args.reuse_output or args.profile in BUFFER_METHODS:
                    transposed = w.T
                    torch_out, triton_out, bound_out = (a.new_empty((m, n)) for _ in range(3))
                    launcher = _partial[(triton.cdiv(m, 16) * triton.cdiv(n, 32), 1)]
                    args_bound = (a, w, bound_out, m, n, k, 16, 32, 64, 1)

                    def run_bound():
                        launcher(*args_bound, num_warps=4)
                        return bound_out

                    prepared = prepare_linear(a, w)
                    methods.update({
                        "triton-prepared": prepared,
                        "torch-mm": lambda: torch.mm(a, transposed),
                        "torch-out": lambda: torch.mm(a, transposed, out=torch_out),
                        "triton-out": lambda: linear_splitk(a, w, tile_n=32, tile_k=64, out=triton_out),
                        "triton-bound": run_bound,
                    })
                reference = (a.double() @ w.double().T).to(dtype)
                tol = 0.002 if dtype == torch.float16 else 0.008
                for name, run in methods.items():
                    result = run()
                    torch.testing.assert_close(result, reference, atol=tol, rtol=tol)
                    error = result.float() - reference.float()
                    quality.writerow((m, n, k, str(dtype), name, error.abs().max().item(),
                                      error.square().mean().sqrt().item(), (error != 0).sum().item()))
                    if not name.startswith("torch"):
                        expected = result.clone() if name in ("triton-out", "triton-bound", "triton-prepared") else result
                        torch.testing.assert_close(run(), expected, atol=0, rtol=0)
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
                graphs = {label: capture(method) for label, method in methods.items()}
                names = tuple(methods)
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(len(names)):
                        shift = (repeat + args.phase) % len(names)
                        for name in names[shift:] + names[:shift]:
                            run = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            elapsed = sample(run, clock, 12, start, end)
                            workspace = int(name[1:]) * m * n * 4 if name.startswith("k") and name != "k1" else 0
                            if name in TAIL_METHODS:
                                tiles = triton.cdiv(m, 16) * triton.cdiv(n, 64)
                                residue = tiles % wave_size
                                span = residue * 16 * 64
                                if residue and name.startswith("compact"):
                                    span = _compact_tail_span(m, n, tiles - residue, 64)
                                workspace = TAIL_METHODS[name] * span * 4
                            if name in stream_methods:
                                tiles = triton.cdiv(m, 16) * triton.cdiv(n, 64)
                                blocks = triton.cdiv(k, 32)
                                workers = min(tiles * blocks, stream_methods[name] * wave_size)
                                if workers > 1 and blocks > 1 and tiles % workers:
                                    slot = min(m, 16) * min(n, 64) if name.startswith("compact-") else 16 * 64
                                    workspace = workers * 2 * slot * 4
                            writer.writerow((m, n, k, str(dtype), clock, name, repeat + 1, round(elapsed, 4), workspace))
                file.flush()
                print(m, n, k, dtype, "passed", flush=True)


if __name__ == "__main__":
    main()
