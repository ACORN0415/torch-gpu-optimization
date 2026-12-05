from pathlib import Path
from subprocess import check_output
from statistics import median
from time import perf_counter

import torch

from torch_gpu_optimization._historical import historical_builtins

from torch_gpu_optimization.sparse.spmm.benchmarks.sparse_spmm_locality_bench import load_matrix
from torch_gpu_optimization.sparse.attention.sparse_attention_hybrid import make_attention_window_plan as new_plan



def original_builder():
    source = check_output(["git", "show", "03c337b:sparse_attention_hybrid.py"], text=True)
    namespace = {
        "__name__": "original_hybrid_attention",
        "__builtins__": historical_builtins({
            "sparse_row_softmax": "torch_gpu_optimization.sparse.attention.sparse_row_softmax",
        }),
    }
    cpu_source = source.split("\n\n@triton.jit", 1)[0]
    exec(compile(cpu_source, "03c337b:sparse_attention_hybrid.py", "exec"), namespace)
    return namespace["make_attention_window_plan"]


old_plan = original_builder()


def assert_same(a, b):
    for x, y in zip(a, b, strict=True):
        if isinstance(x, torch.Tensor):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
        elif hasattr(x, "row_ids"):
            assert x[:3] == y[:3] and x.bands == y.bands
            torch.testing.assert_close(x.row_ids, y.row_ids, atol=0, rtol=0)
        else:
            assert x == y


torch.set_num_threads(2)
for count in (0, 1, 16, 17, 97):
    lengths = torch.tensor([i % 6 for i in range(count)], dtype=torch.int32)
    offsets = torch.cat((torch.zeros(1, dtype=torch.int32), lengths.cumsum(0, dtype=torch.int32)))
    cols = torch.tensor([j for d in lengths.tolist() for j in range(d)], dtype=torch.int32)
    for adaptive in (False, True):
        opts = dict(minimum=1, key_tile=128, adaptive_keys=adaptive)
        assert_same(old_plan(offsets, cols, (count, 16), **opts),
                    new_plan(offsets, cols, (count, 16), **opts))
for name in ("bcsstk17.tar.gz", "cage12.tar.gz", "wiki-Vote.txt.gz"):
    offsets, cols, _, shape = load_matrix(Path("results/local/spmm-matrices") / name)
    for minimum in (128, 256):
        for adaptive in (False, True):
            opts = dict(key_tile=128, minimum=minimum, adaptive_keys=adaptive)
            baseline = old_plan(offsets, cols, shape, **opts)
            assert_same(baseline, new_plan(offsets, cols, shape, **opts))
            timings = [[], []]
            for trial in range(5):
                for i in (trial % 2, 1 - trial % 2):
                    build = (old_plan, new_plan)[i]
                    start = perf_counter()
                    plan = build(offsets, cols, shape, **opts)
                    timings[i].append((perf_counter() - start) * 1e3)
                    del plan
            print(name, minimum, adaptive, *(round(median(x), 2) for x in timings), flush=True)
