"""Check exact outputs and time fused vs materialized single-row INT8 projections."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import torch
import triton

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture, sample
from torch_gpu_optimization.linear.linear_int8 import linear_int8, linear_int8_single, quantize_rows_int8
from torch_gpu_optimization.linear.benchmarks.linear_int8_bench import problem


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1987)
    (args.out / "environment.json").write_text(json.dumps(dict(
        device=torch.cuda.get_device_name(), torch=str(torch.__version__), triton=triton.__version__,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent, text=True).strip()), indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f:
        wri = csv.writer(f, lineterminator="\n")
        wri.writerow(("n", "k", "method", "repeat", "graph_us"))
        for n, k in ((73, 79), (1024, 1024), (2048, 1024), (2048, 4096)):
            _, w, _, sw, bias = problem(1, n, k)
            for mode in ("plain", "smooth", "zero", "ties"):
                x = torch.randn((1, k), device="cuda", dtype=torch.bfloat16)
                if mode == "zero":
                    x.zero_()
                if mode == "ties":
                    x.zero_()
                    x[0, :5] = x.new_tensor([127, 0.5, 1.5, -0.5, -2.5])
                inverse = torch.rand(k, device="cuda") + 0.5 if mode == "smooth" else None

                def baseline():
                    q, s = quantize_rows_int8(x, inverse_channel_scale=inverse)
                    return linear_int8(q, w, s, sw, bias, tile=(16, 64, 64))

                methods = {"separate": baseline}
                methods.update({str(tile): lambda tile=tile: linear_int8_single(
                    x, w, sw, bias, inverse_channel_scale=inverse, tile=tile) for tile in (4, 8, 16)})
                ref = baseline()
                for call in methods.values():
                    torch.testing.assert_close(call().view(torch.int16), ref.view(torch.int16), atol=0, rtol=0)
                if mode != "smooth":
                    continue
                graphs = {name: capture(call) for name, call in methods.items()}
                names = tuple(methods)
                for i in range(8):
                    shift = i % len(names)
                    for method in names[shift:] + names[:shift]:
                        us = sample(graphs[method].replay, "graph-gpu", 12, start, end)
                        wri.writerow((n, k, method, i + 1, round(us, 4)))
            f.flush()
            print(n, k, "exact", flush=True)


if __name__ == "__main__":
    main()
