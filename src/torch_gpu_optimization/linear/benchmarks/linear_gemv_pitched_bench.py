"""Measure logical-K-preserving weight alignment for prepared GEMV."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
from time import perf_counter

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_gemv_split import pack_gemv_weight, prepare_gemv_split
from torch_gpu_optimization.linear.benchmarks.linear_splitk_bench import inputs

CASES = ((513, 8209), (4033, 4097), (193, 65543), (4096, 4096))
METHODS = ("torch-original", "torch-pitched", "simt-original", "simt-pitched")
BULK_METHODS = ("simt-bulk-original", "simt-bulk-pitched")


def check_pitch():
    for dtype in (torch.float16, torch.bfloat16):
        for logical_k in (63, 256, 257, 1537):
            backing = torch.randn((7, logical_k + 1), device="cuda", dtype=dtype)
            source = backing[:, 1:]
            a = torch.randn((1, logical_k), device="cuda", dtype=dtype) / logical_k**0.5
            pitched = pack_gemv_weight(source)
            assert pitched.shape == source.shape and pitched.stride(0) % 64 == 0
            assert pitched.data_ptr() % 128 == 0
            assert pack_gemv_weight(pitched) is pitched
            torch.testing.assert_close(source, pitched, atol=0, rtol=0)
            before = pitched.clone()
            source.add_(1)
            torch.testing.assert_close(pitched, before, atol=0, rtol=0)
            try:
                prepare_gemv_split(a, pitched, out=pitched[:1, :7])
            except ValueError as error:
                assert "non-aliasing" in str(error)
            else:
                raise AssertionError("Expected overlapping output to be rejected")
            for fast_bulk in (False, True):
                run = prepare_gemv_split(a, pitched, splits=8, fast_bulk=fast_bulk)
                out = run()
                graph = capture(run)
                a.mul_(0.5)
                pitched.add_(0.125)
                out.fill_(float("nan"))
                graph.replay()
                torch.testing.assert_close(out, (a.double() @ pitched.double().T).to(dtype), atol=0.008, rtol=0.008)
        packed = torch.empty((7, 0), device="cuda", dtype=dtype)
        assert pack_gemv_weight(packed) is packed
    print("Pitched GEMV misaligned source, padding, no-op, odd K and Graph replay passed", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--fast-bulk", action="store_true")
    parser.add_argument("--profile", choices=(*METHODS, *BULK_METHODS))
    parser.add_argument("--profile-case", type=int, choices=range(len(CASES)), default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(8119 + args.phase)
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    check_pitch()
    use_bulk = args.fast_bulk or args.profile in BULK_METHODS
    names = (*METHODS, *BULK_METHODS) if use_bulk else METHODS
    meta = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
                phase=args.phase, profile=args.profile, profile_case=args.profile_case if args.profile else None,
                commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(meta, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with ((args.out / "latency.csv").open("w", newline="") as log,
          (args.out / "layout.csv").open("w", newline="") as layouts):
        writer = csv.writer(log, lineterminator="\n")
        layout = csv.writer(layouts, lineterminator="\n")
        writer.writerow(("n", "k", "dtype", "clock", "method", "repeat", "us"))
        layout.writerow(("n", "k", "dtype", "trial", "pack_us", "original_stride", "pitched_stride",
                         "original_storage_bytes", "pitched_storage_bytes", "simt_max_abs",
                         "simt_layout_max_abs", "simt_layout_differences"))
        for dtype in ((torch.float16,) if args.profile else (torch.float16, torch.bfloat16)):
            for n, k in ((CASES[args.profile_case],) if args.profile else CASES):
                a, weight = inputs((1, n, k), dtype)
                pitched = pack_gemv_weight(weight)
                torch.testing.assert_close(pitched, weight, atol=0, rtol=0)
                outs = [a.new_empty((1, n)) for _ in names]
                config = dict(splits=16 if k >= 65536 else 1, rows_per_cta=2 if k >= 65536 else 4,
                              block_k=512, num_warps=4)
                orig_t, pitch_t = weight.T, pitched.T
                methods = {
                    "torch-original": lambda: torch.mm(a, orig_t, out=outs[0]),
                    "torch-pitched": lambda: torch.mm(a, pitch_t, out=outs[1]),
                    "simt-original": prepare_gemv_split(a, weight, out=outs[2], **config),
                    "simt-pitched": prepare_gemv_split(a, pitched, out=outs[3], **config),
                }
                if use_bulk:
                    methods["simt-bulk-original"] = prepare_gemv_split(a, weight, out=outs[4], fast_bulk=True, **config)
                    methods["simt-bulk-pitched"] = prepare_gemv_split(a, pitched, out=outs[5], fast_bulk=True, **config)
                expected = (a.double() @ weight.double().T).to(dtype)
                max_error = 0.0
                for name, run in methods.items():
                    actual = run()
                    tolerance = 0.002 if dtype == torch.float16 else 0.008
                    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
                    if name.startswith("simt"):
                        max_error = max(max_error, (actual.float() - expected.float()).abs().max().item())
                delta = (outs[2].float() - outs[3].float()).abs()
                layout_error = delta.max().item()
                layout_differences = delta.count_nonzero().item()
                for trial in range(6):
                    torch.cuda.synchronize()
                    before = perf_counter()
                    temporary = pack_gemv_weight(weight)
                    torch.cuda.synchronize()
                    layout.writerow((n, k, str(dtype), trial, (perf_counter()-before)*1e6,
                                     weight.stride(0), pitched.stride(0), weight.untyped_storage().nbytes(),
                                     pitched.untyped_storage().nbytes(), max_error, layout_error, layout_differences))
                    del temporary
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
                graphs = {name: capture(method) for name, method in methods.items()}
                for clock in ("graph-gpu", "eager-wall"):
                    for repeat in range(12):
                        pivot = (args.phase + repeat) % len(names)
                        for name in names[pivot:] + names[:pivot]:
                            run = graphs[name].replay if clock == "graph-gpu" else methods[name]
                            writer.writerow((n, k, str(dtype), clock, name, repeat,
                                             round(sample(run, clock, 12, start, end), 4)))
                log.flush()
                layouts.flush()
                print(n, k, dtype, "passed", flush=True)


if __name__ == "__main__":
    main()
