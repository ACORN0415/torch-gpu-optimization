"""Compare fused token gathering against index_select plus the same grouped GEMM."""

import csv

import torch

from torch_gpu_optimization.grouped.reference.grouped_gemm import grouped_gemm_direct
from torch_gpu_optimization.grouped.benchmarks.grouped_gemm_bench import measure


def test_graph():
    a = torch.randn((13, 65), device="cuda", dtype=torch.float16)
    weights = torch.randn((4, 73, 65), device="cuda", dtype=torch.float16).transpose(-1, -2)
    ids = torch.arange(31, device="cuda") % a.shape[0]
    offsets = torch.tensor([0, 3, 3, 31], device="cuda", dtype=torch.int32)
    grouped_gemm_direct(a, weights, offsets, token_ids=ids)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = grouped_gemm_direct(a, weights, offsets, token_ids=ids)
    for counts in ([0, 3, 0, 28], [1, 0, 21, 9]):
        ids.add_(4).remainder_(a.shape[0])
        offsets.copy_(torch.tensor(counts, device="cuda").cumsum(0, dtype=torch.int32))
        graph.replay()
        packed = a.index_select(0, ids)
        expected = torch.cat([part.float() @ weight.float()
                              for part, weight in zip(packed.split(counts), weights)]).half()
        torch.testing.assert_close(result, expected, rtol=0.003, atol=0.01)
    print("Fused gather CUDA Graph replay passed with changed token IDs and group offsets.", flush=True)


@torch.no_grad()
def main():
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    test_graph()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with open("grouped-gemm-gather.csv", "w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(("experts", "tokens", "assignments", "k", "n", "routing", "indices",
                         "method", "median_us_per_call", "peak_allocated_bytes"))
        for e, tokens, k, n in ((8, 64, 128, 128), (32, 512, 256, 512), (8, 2048, 1024, 1408),
                                (32, 8192, 1024, 1408)):
            a = torch.randn((tokens, k), device="cuda", dtype=torch.float16)
            w = torch.randn((e, n, k), device="cuda", dtype=torch.float16).transpose(-1, -2)
            assignments = tokens * 2
            ordered = torch.arange(tokens, device="cuda").repeat(2)
            shuffled = ordered[torch.randperm(assignments, device="cuda")]
            for routing in ("balanced", "skewed"):
                expert_ids = torch.arange(assignments, device="cuda") % e
                if routing == "skewed":
                    expert_ids[:3 * assignments // 4] = 0
                offsets = torch.bincount(expert_ids, minlength=e).cumsum(0, dtype=torch.int32)
                for order, ids in (("ordered", ordered), ("shuffled", shuffled)):
                    methods = {
                        "separate": lambda: grouped_gemm_direct(a.index_select(0, ids), w, offsets),
                        "fused": lambda: grouped_gemm_direct(a, w, offsets, token_ids=ids),
                    }
                    expected = methods["separate"]()
                    torch.testing.assert_close(methods["fused"](), expected, rtol=0.003, atol=0.01)
                    for name, time_us, peak in measure(methods):
                        record = (e, tokens, assignments, k, n, routing, order, name, round(time_us, 2), peak)
                        writer.writerow(record)
                        print(*record, flush=True)


if __name__ == "__main__":
    main()
