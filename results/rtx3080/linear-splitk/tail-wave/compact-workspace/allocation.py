"""Measure CUDA allocator peak above pre-allocated inputs and output."""

import csv
import sys
import torch

from torch_gpu_optimization.linear.linear_splitk import linear_tail_splitk

with torch.inference_mode():
    torch.manual_seed(1302)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("m", "n", "k", "method", "incremental_peak_bytes"))
    for m, n, k in ((1, 4353, 4099), (16, 4353, 4099), (17, 4353, 4099), (16, 4864, 4096)):
        a = torch.rand((m, k), dtype=torch.float16, device="cuda")
        w = torch.rand((n, k), dtype=torch.float16, device="cuda")
        out = a.new_empty((m, n))
        for compact in (False, True):
            def run():
                return linear_tail_splitk(a, w, splits=4, out=out, compact_workspace=compact)
            run()
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            run()
            torch.cuda.synchronize()
            writer.writerow((m, n, k, "compact" if compact else "padded",
                             torch.cuda.max_memory_allocated() - before))
