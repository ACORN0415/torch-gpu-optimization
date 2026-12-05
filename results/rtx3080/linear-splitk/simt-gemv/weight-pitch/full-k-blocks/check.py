"""Check equal-input masked and bulk/tail GEMV Graph replay."""

import csv
import sys
import torch

from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_schedule_bench import capture
from torch_gpu_optimization.linear.benchmarks.linear_gemv_pitched_bench import CASES
from torch_gpu_optimization.linear.linear_gemv_split import pack_gemv_weight, prepare_gemv_split
from torch_gpu_optimization.linear.benchmarks.linear_splitk_bench import inputs

with torch.inference_mode():
    torch.manual_seed(4421)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("n", "k", "dtype", "pitch", "max_abs_between_layouts", "different_outputs"))
    for dtype in (torch.float16, torch.bfloat16):
        tol = 0.002 if dtype == torch.float16 else 0.008
        for n, k in ((3, 63), (3, 512), *CASES):
            a, original = inputs((1, n, k), dtype)
            pitched = pack_gemv_weight(original)
            config = dict(splits=16 if k >= 65536 or n == 3 else 1, block_k=512,
                          rows_per_cta=2 if k >= 65536 else 4)
            for name, weight in (("original", original), ("pitched", pitched)):
                masked = prepare_gemv_split(a, weight, **config)
                bulk = prepare_gemv_split(a, weight, fast_bulk=True, **config)
                first, second = masked(), bulk()
                g1, g2 = capture(masked), capture(bulk)
                a.mul_(0.5)
                first.fill_(float("nan"))
                second.fill_(float("nan"))
                g1.replay()
                g2.replay()
                expected = (a.double() @ weight.double().T).to(dtype)
                torch.testing.assert_close(first, expected, atol=tol, rtol=tol)
                torch.testing.assert_close(second, expected, atol=tol, rtol=tol)
                delta = (first.float()-second.float()).abs()
                writer.writerow((n, k, str(dtype), name, delta.max().item(), delta.count_nonzero().item()))
