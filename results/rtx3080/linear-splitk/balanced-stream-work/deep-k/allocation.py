"""Measure Stream-K workspace above resident inputs and preallocated output."""

import csv
import sys
import torch

from torch_gpu_optimization.linear.linear_splitk import linear_streamk

with torch.inference_mode():
    torch.manual_seed(1831)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("m", "n", "k", "programs", "layout", "incremental_peak_bytes"))
    for m, n, k in ((1, 63, 131075), (1, 191, 65539), (4, 383, 32771), (16, 1536, 16384)):
        a = torch.randn((m, k), device="cuda", dtype=torch.float16) / k**0.5
        w = torch.randn((n, k), device="cuda", dtype=a.dtype)
        out = a.new_empty((m, n))
        for compact in (False, True):
            def run():
                return linear_streamk(a, w, programs=136, compact_workspace=compact, out=out)

            run()
            torch.cuda.synchronize()
            before = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            run()
            torch.cuda.synchronize()
            writer.writerow((m, n, k, 136, "compact" if compact else "padded",
                             torch.cuda.max_memory_allocated() - before))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
            a.mul_(0.5)
            out.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(out, (a.double() @ w.double().T).half(), atol=0.002, rtol=0.002)
