"""Compare group-128 output tiles without changing the quantization contract."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import torch

from grouped_gemm_schedule_bench import capture, sample
from linear_int8_bench import SHAPES
from linear_int8_block import block_linear
from linear_int8_block_bench import quantize_groups, check_group_linear
from linear_int8_dynamic_bench import TILES


CONFIGS = ((16, 64, 4), (16, 128, 4), (32, 64, 4), (32, 128, 4),
           (64, 64, 4), (64, 128, 4), (32, 128, 8), (64, 64, 8), (64, 128, 8))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--phase", type=int, required=True)
    parser.add_argument("--profile", nargs=3, type=int, metavar=("BM", "BN", "WARPS"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(1951 + args.phase)
    check_group_linear()
    metadata = dict(phase=args.phase, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"],
                        cwd=Path(__file__).resolve().parent, text=True).strip())
    (args.out / "environment.json").write_text(json.dumps(metadata, indent=2) + "\n")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with (args.out / "latency.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("m", "n", "k", "bm", "bn", "warps", "repeat", "graph_us"))
        cases = list(zip(SHAPES, TILES))
        for (m, n, k), baseline in (cases[-1:] if args.profile else cases):
            x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
            x[:, :1024:256] *= 32
            w = torch.randn((n, k), device="cuda", dtype=torch.bfloat16)
            qw, sw = quantize_groups(w, 128)

            def call(config):
                bm, bn, warps = config
                qx, sx = quantize_groups(x, 128)
                return block_linear(qx, qw, sx, sw, group=128, tile=(bm, bn), num_warps=warps)

            ref = call((*baseline[:2], 4))
            if args.profile:
                config = tuple(args.profile)
                torch.testing.assert_close(call(config), ref, atol=0, rtol=0)
                torch.cuda.synchronize()
                torch.cuda.profiler.start()
                try:
                    for _ in range(32):
                        call(config)
                    torch.cuda.synchronize()
                finally:
                    torch.cuda.profiler.stop()
                return
            graphs = {}
            for config in CONFIGS:
                torch.testing.assert_close(call(config), ref, atol=0, rtol=0)
                graphs[config] = capture(lambda config=config: call(config))
            for repeat in range(5):
                i = (repeat + args.phase) % len(CONFIGS)
                for config in CONFIGS[i:] + CONFIGS[:i]:
                    us = sample(graphs[config].replay, "graph-gpu", 12, start, end)
                    writer.writerow((m, n, k, *config, repeat + 1, round(us, 4)))
            f.flush()
            print(m, n, k, "passed", flush=True)


if __name__ == "__main__":
    main()
