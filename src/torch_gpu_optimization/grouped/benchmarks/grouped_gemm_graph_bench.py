"""Compare matched tile sizes using CUDA events during graph replay."""

import csv
from statistics import median

import torch

from torch_gpu_optimization.grouped.reference.grouped_gemm import grouped_gemm_direct, grouped_gemm_mapped
from torch_gpu_optimization.grouped.grouped_gemm_persistent import grouped_gemm_persistent


def capture(method, a, weights, offsets, config):
    method(a, weights, offsets, config=config)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = method(a, weights, offsets, config=config)
    return graph, output


def reference(a, weights, counts):
    return torch.cat([part.float() @ weight.float()
                      for part, weight in zip(a.split(counts), weights)]).half()


def time_graph(graph, start, end):
    start.record()
    for _ in range(25):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / 25


@torch.no_grad()
def main():
    torch.manual_seed(31)
    torch.backends.cuda.matmul.allow_tf32 = False
    methods = {
        "persistent-packed": grouped_gemm_persistent,
        "direct": grouped_gemm_direct,
        "mapped": grouped_gemm_mapped,
    }
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    with open("grouped-gemm-graph.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("groups", "rows", "k", "n", "tile_m", "tile_n", "routing",
                         "method", "median_gpu_us", "min_gpu_us", "max_gpu_us"))
        for e, m, k, n in ((8, 64, 128, 128), (32, 1024, 256, 512), (8, 4096, 1024, 1408)):
            a = torch.randn(m, k, device="cuda", dtype=torch.float16)
            weights = torch.randn(e, n, k, device="cuda", dtype=torch.float16).transpose(-1, -2)
            balanced = [m // e] * e
            skewed = [0] * e
            skewed[0] = 3 * m // 4
            for i in range(m - skewed[0]):
                skewed[1 + i % (e - 1)] += 1
            offsets = torch.empty(e, device="cuda", dtype=torch.int32)
            cases = {}
            for routing, counts in (("balanced", balanced), ("skewed", skewed)):
                cases[routing] = (torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32),
                                  reference(a, weights, counts))

            for bm, bn in ((16, 32), (32, 64), (64, 128)):
                config = {"BLOCK_M": bm, "BLOCK_N": bn}
                offsets.copy_(cases["balanced"][0])
                graphs = {name: capture(method, a, weights, offsets, config)
                          for name, method in methods.items()}
                for routing, (ends, expected) in cases.items():
                    offsets.copy_(ends)
                    samples = {name: [] for name in graphs}
                    for graph, output in graphs.values():
                        graph.replay()
                        torch.testing.assert_close(output, expected, rtol=0.003, atol=0.01)
                    names = list(graphs)
                    for repeat in range(9):
                        shift = repeat % len(names)
                        for name in names[shift:] + names[:shift]:
                            samples[name].append(time_graph(graphs[name][0], start, end))
                    for name, values in samples.items():
                        writer.writerow((e, m, k, n, bm, bn, routing, name, round(median(values), 2),
                                         round(min(values), 2), round(max(values), 2)))
                del graphs


if __name__ == "__main__":
    main()
