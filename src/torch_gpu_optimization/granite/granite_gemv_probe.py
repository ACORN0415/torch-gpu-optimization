"""Measure Granite one-token projection kernels and weight-stream proxies."""

import argparse
import csv
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from torch_gpu_optimization.grouped.reference.grouped_gemm import grouped_gemm_direct
from torch_gpu_optimization.granite.granite_decode_gemv import ordered_project, project as gemv_project


@triton.jit
def _stream(weights, checksum, stride, size: tl.constexpr, width: tl.constexpr, convert: tl.constexpr):
    expert = tl.program_id(0)
    tile = tl.program_id(1)
    ix = tile * width + tl.arange(0, width)
    values = tl.load(weights + expert * stride + ix, ix < size, 0)
    if convert:
        total = tl.sum(values.to(tl.float32))
    else:
        total = tl.sum(values.to(tl.int32))
    tl.store(checksum + expert * tl.num_programs(1) + tile, total)


def graph_samples(methods, repeats=9):
    graphs = {}
    for name, method in methods.items():
        method()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            method()
        graphs[name] = graph
    samples = {name: [] for name in graphs}
    names = tuple(graphs)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for repeat in range(repeats):
        offset = repeat % len(names)
        for name in names[offset:] + names[:offset]:
            start.record()
            for _ in range(10):
                graphs[name].replay()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) * 1000 / 240)
    return samples


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(751)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(("projection", "method", "median_gpu_us_per_layer", "weight_bytes_per_layer",
                         "samples_gpu_us"))
        for label, k, n, swiglu in (("gate-up", 1024, 1024, True), ("down", 512, 1024, False)):
            # Separate weights per layer model a decode sequence larger than Ada's L2.
            packed = [torch.randint(-127, 128, (8, n, k), device="cuda", dtype=torch.int8) for _ in range(24)]
            floating = [weight.half() * 0.01 for weight in packed]
            acts = [torch.randn(1 if swiglu else 8, k, device="cuda", dtype=torch.float16) for _ in packed]
            scales = torch.full((8, n), 0.01, device="cuda")
            offsets = torch.arange(1, 9, device="cuda", dtype=torch.int32)
            tokens = torch.zeros(8, device="cuda", dtype=torch.int32) if swiglu else None
            output = torch.empty((8, n // 2 if swiglu else n), device="cuda", dtype=torch.float16)
            tiles = triton.cdiv(k * n, 2048)
            checksum = torch.empty((8, tiles), device="cuda")

            def stream(convert):
                for w in packed:
                    _stream[(8, tiles)](w, checksum, w.stride(0), k * n, 2048, convert)

            ids = torch.arange(8, device="cuda", dtype=torch.int32)

            def gemv(projection):
                for a, w in zip(acts, packed):
                    projection(a, w.transpose(-1, -2), scales, ids, swiglu=swiglu, out=output)

            def project(weights):
                for a, w in zip(acts, weights):
                    grouped_gemm_direct(a, w.transpose(-1, -2), offsets, out=output, token_ids=tokens,
                                        swiglu=swiglu, weight_scales=scales if w.dtype == torch.int8 else None)

            project(packed)
            expected = output.clone()
            gemv(gemv_project)
            torch.testing.assert_close(output, expected, rtol=0.003, atol=0.02)
            gemv(ordered_project)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)

            methods = {"gemv": lambda: gemv(gemv_project), "gemv-ordered": lambda: gemv(ordered_project),
                       "int8-stream": lambda: stream(False), "int8-to-fp32-stream": lambda: stream(True),
                       "w8a16": lambda: project(packed), "fp16-preconverted": lambda: project(floating)}
            for name, samples in graph_samples(methods).items():
                timing = round(median(samples), 3)
                weight_bytes = 8 * k * n * (2 if name == "fp16-preconverted" else 1)
                writer.writerow((label, name, timing, weight_bytes, " ".join(f"{x:.3f}" for x in samples)))
                print(label, name, timing, flush=True)


if __name__ == "__main__":
    main()
